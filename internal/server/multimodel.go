package server

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"

	"github.com/cdlus/infer/internal/scheduler"
	"github.com/cdlus/infer/internal/tokenizer"
)

// ModelEntry describes an available GGUF model advertised by GET /v1/models.
type ModelEntry struct {
	ID   string
	Path string
}

// ModelLoader loads a GGUF file into a ready-to-serve Runner, tokenizer, architecture name,
// and cleanup function (called before swapping to another model or on shutdown).
type ModelLoader func(modelPath string) (runner Runner, tok *tokenizer.Tokenizer, arch string, closeFn func(), err error)

// ModelSwitcher is optionally implemented by a Runner that manages multiple GGUF models
// and hot-swaps them on demand when Open WebUI / OpenAI clients select a different model ID.
type ModelSwitcher interface {
	ListModels() []ModelEntry
	ActiveModel() (id, arch string, tok *tokenizer.Tokenizer)
	EnsureModel(modelID string) (id, arch string, tok *tokenizer.Tokenizer, err error)
}

// MultiModelRunner advertises all GGUF files in a models directory and keeps one active
// accelerator engine hot in memory, cleanly unloading and hot-loading on model switch.
type MultiModelRunner struct {
	modelsDir string
	loader    ModelLoader

	mu        sync.RWMutex
	models    []ModelEntry
	byID      map[string]ModelEntry
	activeID  string
	activeArc string
	activeTok *tokenizer.Tokenizer
	activeRun Runner
	activeCls func()
}

// NewMultiModelRunner scans modelsDir for *.gguf files, pre-loads initialModelPath
// (if non-empty, otherwise the first model found), and returns a hot-swapping Runner.
func NewMultiModelRunner(modelsDir, initialModelPath string, loader ModelLoader) (*MultiModelRunner, error) {
	if loader == nil {
		return nil, fmt.Errorf("server: nil ModelLoader")
	}
	m := &MultiModelRunner{
		modelsDir: modelsDir,
		loader:    loader,
		byID:      make(map[string]ModelEntry),
	}
	if err := m.scanModels(initialModelPath); err != nil {
		return nil, err
	}
	if len(m.models) == 0 {
		return nil, fmt.Errorf("server: no .gguf models found in %q", modelsDir)
	}

	initID := m.models[0].ID
	if initialModelPath != "" {
		base := filepath.Base(initialModelPath)
		if _, ok := m.byID[base]; ok {
			initID = base
		}
	}
	if _, _, _, err := m.EnsureModel(initID); err != nil {
		return nil, err
	}
	return m, nil
}

func (m *MultiModelRunner) scanModels(extraModelPath string) error {
	seen := make(map[string]ModelEntry)
	if m.modelsDir != "" {
		entries, err := os.ReadDir(m.modelsDir)
		if err != nil {
			return fmt.Errorf("server: read models dir %q: %w", m.modelsDir, err)
		}
		for _, de := range entries {
			if de.IsDir() || !strings.HasSuffix(strings.ToLower(de.Name()), ".gguf") {
				continue
			}
			full := filepath.Join(m.modelsDir, de.Name())
			seen[de.Name()] = ModelEntry{ID: de.Name(), Path: full}
		}
	}
	if extraModelPath != "" {
		base := filepath.Base(extraModelPath)
		if _, ok := seen[base]; !ok {
			if _, err := os.Stat(extraModelPath); err == nil {
				seen[base] = ModelEntry{ID: base, Path: extraModelPath}
			}
		}
	}
	list := make([]ModelEntry, 0, len(seen))
	for _, e := range seen {
		list = append(list, e)
	}
	sort.Slice(list, func(i, j int) bool { return list[i].ID < list[j].ID })
	m.models = list
	m.byID = seen
	return nil
}

// ListModels refreshes and returns all available *.gguf models.
func (m *MultiModelRunner) ListModels() []ModelEntry {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.modelsDir != "" {
		activePath := ""
		if cur, ok := m.byID[m.activeID]; ok {
			activePath = cur.Path
		}
		_ = m.scanModels(activePath)
	}
	out := make([]ModelEntry, len(m.models))
	copy(out, m.models)
	return out
}

// ActiveModel returns the currently loaded model ID, architecture, and tokenizer.
func (m *MultiModelRunner) ActiveModel() (id, arch string, tok *tokenizer.Tokenizer) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.activeID, m.activeArc, m.activeTok
}

// EnsureModel ensures modelID is loaded and active (hot-swapping cleanly if needed).
// Empty modelID keeps the currently active model.
func (m *MultiModelRunner) EnsureModel(modelID string) (id, arch string, tok *tokenizer.Tokenizer, err error) {
	reqID := strings.TrimSpace(modelID)

	// Fast read-lock path when requested model is already active.
	m.mu.RLock()
	if m.activeRun != nil && (reqID == "" || reqID == m.activeID) {
		id, arch, tok = m.activeID, m.activeArc, m.activeTok
		m.mu.RUnlock()
		return id, arch, tok, nil
	}
	m.mu.RUnlock()

	m.mu.Lock()
	defer m.mu.Unlock()
	if m.activeRun != nil && (reqID == "" || reqID == m.activeID) {
		return m.activeID, m.activeArc, m.activeTok, nil
	}
	entry, ok := m.byID[reqID]
	if !ok && m.modelsDir != "" {
		// Rescan in case user dropped a new GGUF into modelsDir while server was running!
		_ = m.scanModels("")
		entry, ok = m.byID[reqID]
	}
	if !ok {
		// Case-insensitive or stem fallback (e.g. "Qwen3-0.6B-Q8_0" without ".gguf")
		lowerReq := strings.ToLower(reqID)
		for _, e := range m.models {
			le := strings.ToLower(e.ID)
			if le == lowerReq || strings.TrimSuffix(le, ".gguf") == lowerReq {
				entry = e
				ok = true
				break
			}
		}
	}
	if !ok {
		if m.activeRun != nil {
			// Unknown alias from a client: fall back cleanly to active model if it looks like a generic default,
			// otherwise report available models clearly.
			return "", "", nil, fmt.Errorf("model %q not found (available: %s)", reqID, m.modelIDListLocked())
		}
		return "", "", nil, fmt.Errorf("model %q not found", reqID)
	}

	// Unload previous model cleanly BEFORE allocating new NPU/GPU/RAM buffers!
	if m.activeCls != nil {
		m.activeCls()
		m.activeCls = nil
	}
	m.activeRun = nil
	m.activeTok = nil
	m.activeID = ""
	m.activeArc = ""

	fmt.Fprintf(os.Stderr, "[infer] Hot-loading model: %s (%s)\n", entry.ID, entry.Path)
	run, tk, arc, cls, lerr := m.loader(entry.Path)
	if lerr != nil {
		return "", "", nil, fmt.Errorf("load model %s: %w", entry.ID, lerr)
	}
	m.activeID = entry.ID
	m.activeArc = strings.ToLower(arc)
	m.activeTok = tk
	m.activeRun = run
	m.activeCls = cls
	return m.activeID, m.activeArc, m.activeTok, nil
}

func (m *MultiModelRunner) modelIDListLocked() string {
	ids := make([]string, len(m.models))
	for i, e := range m.models {
		ids[i] = e.ID
	}
	return strings.Join(ids, ", ")
}

// Close unloads the active model and releases all accelerator resources.
func (m *MultiModelRunner) Close() {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.activeCls != nil {
		m.activeCls()
		m.activeCls = nil
	}
	m.activeRun = nil
}

func (m *MultiModelRunner) Submit(req scheduler.Request) (<-chan scheduler.TokenEvent, error) {
	m.mu.RLock()
	run := m.activeRun
	m.mu.RUnlock()
	if run == nil {
		return nil, fmt.Errorf("no active model loaded")
	}
	return run.Submit(req)
}

func (m *MultiModelRunner) Stats() scheduler.Stats {
	m.mu.RLock()
	run := m.activeRun
	m.mu.RUnlock()
	if run == nil {
		return scheduler.Stats{}
	}
	return run.Stats()
}

func (m *MultiModelRunner) DeviceInfo() DeviceInfo {
	m.mu.RLock()
	run := m.activeRun
	m.mu.RUnlock()
	if run == nil {
		return DeviceInfo{}
	}
	return run.DeviceInfo()
}

func (m *MultiModelRunner) ResetKV() {
	m.mu.RLock()
	run := m.activeRun
	m.mu.RUnlock()
	if run != nil {
		run.ResetKV()
	}
}
