// Package cache centralizes persistent disk caching for hardware/model shape
// profiles and compiled accelerator binaries across CPU, GPU, NPU, and Hybrid.
package cache

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"runtime"

	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/hwprobe"
	"github.com/cdlus/infer/internal/kernel"
	"github.com/cdlus/infer/internal/modelprobe"
	"github.com/cdlus/infer/internal/pool"
)

// DefaultDir returns the user-level persistent cache directory for infer
// (e.g. %LOCALAPPDATA%\infer\cache_v1 on Windows, ~/.cache/infer/cache_v1 on Linux).
func DefaultDir() string {
	ucd, err := os.UserCacheDir()
	if err != nil || ucd == "" {
		return ""
	}
	return filepath.Join(ucd, "infer", "cache_v1")
}

// HWKey returns a deterministic cache key encoding OS, CPU arch, core count,
// ISA capabilities, and requested worker thread cap.
func HWKey(threads int) string {
	return fmt.Sprintf("hw2_%s_%s_%dc_dp%v_i8mm%v_bf16%v_fp16%v_fhm%v_fcma%v_avx2%v_t%d",
		runtime.GOOS, runtime.GOARCH, runtime.NumCPU(),
		kernel.ActiveFeatures.HasARM64DP, kernel.ActiveFeatures.HasARM64I8MM,
		kernel.ActiveFeatures.HasARM64BF16, kernel.ActiveFeatures.HasARM64FP16,
		kernel.ActiveFeatures.HasARM64FHM, kernel.ActiveFeatures.HasARM64FCMA,
		kernel.ActiveFeatures.HasAVX2, threads)
}

// LoadOrProbeHW loads a cached CPU HardwareProfile from cacheDir when valid,
// or probes the host live and saves the profile to cacheDir.
func LoadOrProbeHW(cacheDir string, p *pool.Pool, threads int, quick bool) *hwprobe.HardwareProfile {
	hwKey := HWKey(threads)
	if cacheDir != "" {
		if cached, err := hwprobe.LoadJSON(filepath.Join(cacheDir, hwKey+".json")); err == nil && cached.NumCPU == runtime.NumCPU() {
			return cached
		}
	}
	hw := hwprobe.Probe(p, hwprobe.Options{Quick: quick, MaxThreads: threads})
	if cacheDir != "" {
		_ = os.MkdirAll(cacheDir, 0o755)
		_ = hw.SaveJSON(filepath.Join(cacheDir, hwKey+".json"))
	}
	return hw
}

// LoadOrProbeModel loads a cached CPU ModelProfile for gf from cacheDir when valid,
// or empirically analyzes gf's unique tensor shapes live and saves the result.
func LoadOrProbeModel(cacheDir string, threads int, gf *gguf.File, hw *hwprobe.HardwareProfile, p *pool.Pool, quick bool) *modelprobe.ModelProfile {
	var mpCachePath string
	if cacheDir != "" && gf != nil && gf.Path != "" {
		absP, _ := filepath.Abs(gf.Path)
		msum := sha256.Sum256([]byte(fmt.Sprintf("%s|%s|%d|%d", HWKey(threads), absP, gf.FileSize, gf.ModTimeUnix)))
		mpCachePath = filepath.Join(cacheDir, "mp_"+hex.EncodeToString(msum[:8])+".json")
		if cached, err := modelprobe.LoadJSON(mpCachePath); err == nil && cached.NLayers > 0 && len(cached.UniqueShapes) > 0 {
			return cached
		}
	}
	mp := modelprobe.Analyze(gf, hw, p, modelprobe.Options{Quick: quick})
	if mpCachePath != "" {
		_ = os.MkdirAll(cacheDir, 0o755)
		_ = mp.SaveJSON(mpCachePath)
	}
	return mp
}
