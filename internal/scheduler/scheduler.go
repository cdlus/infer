package scheduler

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"github.com/cdlus/infer/internal/arena"
	"github.com/cdlus/infer/internal/engine"
	"github.com/cdlus/infer/internal/kvcache"
	"github.com/cdlus/infer/internal/tokenizer"
)

// Config tunes the continuous-batching iteration-level scheduler.
type Config struct {
	MaxBatchSize         int           // Max concurrent running sequences (default 16)
	ChunkedPrefillTokens int           // Max prefill tokens scheduled per batch iteration (default 128)
	MaxTotalTokens       int           // Total physical KV pool capacity in tokens (default 4096)
	KVDType              kvcache.DType // KV cache precision (default DTypeF16)
	BaseSeed             uint64        // Base RNG seed for per-slot samplers
}

// Request submits a prompt to the continuous-batching scheduler.
type Request struct {
	Ctx          context.Context
	PromptTokens []int
	MaxTokens    int
	Sample       engine.SampleParams
	StopTokens   []int
}

// TokenEvent is emitted on the response stream channel as each token is generated.
type TokenEvent struct {
	TokenID          int
	Text             string
	Done             bool
	FinishReason     string // "", "stop", "length", "cancelled", "error"
	PromptTokens     int
	CachedTokens     int
	CompletionTokens int
	TTFTMs           float64
	TotalMs          float64
	Err              error
}

// Stats provides a live snapshot of scheduler, RadixAttention, and PagedKV health.
type Stats struct {
	ActiveRequests       int64
	QueuedRequests       int64
	TotalRequests        int64
	CompletedRequests    int64
	TotalSteps           int64
	TotalPromptTokens    int64
	TotalCachedTokens    int64
	TotalGeneratedTokens int64
	Radix                kvcache.RadixStats
	Paged                kvcache.PagedStats
}

type seqState uint8

const (
	seqFree seqState = iota
	seqPrefill
	seqDecode
)

type activeSeq struct {
	id           uint64
	state        seqState
	ctx          context.Context
	stream       chan TokenEvent
	startTime    time.Time
	firstTokTime time.Time
	hasFirstTok  bool

	promptTokens []int
	promptLen    int
	prefillPos   int // next prompt index to compute
	cachedTokens int
	genCount     int
	maxTokens    int
	seqLen       int // total tokens written into KV so far
	nextTok      int // next decode token ID
	sample       engine.SampleParams
	stopTokens   []int

	radixNode  int32
	numBlocks  int
	blockTable []int32
	allTokens  []int
	logits     []float32
	sampler    *engine.Sampler
}

type queuedReq struct {
	id     uint64
	req    Request
	stream chan TokenEvent
	submit time.Time
}

// Scheduler runs an Orca / vLLM / SGLang style iteration-level continuous-batching loop
// backed by PagedPool (zero-copy CoW KV blocks) and RadixTree (shared-prefix KV reuse).
type Scheduler struct {
	eng       *engine.Engine
	tok       *tokenizer.Tokenizer
	cfg       Config
	pagedPool *kvcache.PagedPool
	radixTree *kvcache.RadixTree
	slotArena *arena.Arena

	slots    []activeSeq
	batchBuf []engine.PagedTokenInput
	batchMap []int // maps batchBuf[i] -> slot index

	submitCh chan queuedReq
	stopCh   chan struct{}
	doneCh   chan struct{}
	stopOnce sync.Once
	nextID   atomic.Uint64

	// Live telemetry (read lock-free by /metrics and callers)
	statMu      sync.RWMutex
	activeReqs  atomic.Int64
	queuedReqs  atomic.Int64
	totalReqs   atomic.Int64
	doneReqs    atomic.Int64
	totalSteps  atomic.Int64
	totalPrompt atomic.Int64
	totalCached atomic.Int64
	totalGen    atomic.Int64
}

// New creates and starts a continuous-batching Scheduler over an existing CPU Engine.
func New(eng *engine.Engine, tok *tokenizer.Tokenizer, cfg Config) (*Scheduler, error) {
	if eng == nil || tok == nil {
		return nil, fmt.Errorf("scheduler: nil engine or tokenizer")
	}
	if cfg.MaxBatchSize <= 0 {
		cfg.MaxBatchSize = 16
	}
	if cfg.MaxBatchSize > 64 {
		cfg.MaxBatchSize = 64
	}
	if cfg.ChunkedPrefillTokens <= 0 {
		cfg.ChunkedPrefillTokens = 128
	}
	if cfg.MaxTotalTokens <= 0 {
		cfg.MaxTotalTokens = 4096
	}
	if cfg.KVDType != kvcache.DTypeF32 {
		cfg.KVDType = kvcache.DTypeF16
	}
	if cfg.BaseSeed == 0 {
		cfg.BaseSeed = 42
	}

	plan := eng.Plan
	kvLayers := plan.Spec.NumAttnLayers
	if kvLayers <= 0 {
		kvLayers = plan.NLayers
	}
	numBlocks := (cfg.MaxTotalTokens + kvcache.PageBlockSize - 1) / kvcache.PageBlockSize
	if numBlocks < cfg.MaxBatchSize*2 {
		numBlocks = cfg.MaxBatchSize * 2
	}

	pagedPool, err := kvcache.NewPagedPool(kvcache.PagedConfig{
		NLayers:   kvLayers,
		NumBlocks: numBlocks,
		NKVHeads:  plan.NKVHeads,
		HeadDim:   plan.HeadDim,
		DType:     cfg.KVDType,
	})
	if err != nil {
		return nil, fmt.Errorf("scheduler: paged pool init: %w", err)
	}
	radixTree := kvcache.NewRadixTree(pagedPool)

	// Pre-allocate all per-slot logit buffers and sampler arenas up front (0 runtime allocs!)
	maxSeq := plan.MaxSeqLen
	maxBlocksPerSeq := (maxSeq + kvcache.PageBlockSize - 1) / kvcache.PageBlockSize
	// Sampler uses VocabSize*8B for probIdx; logits use VocabSize*4B.
	slotArenaBytes := cfg.MaxBatchSize*(plan.VocabSize*16+maxBlocksPerSeq*4+maxSeq*8) + (256 << 10)
	slotArena := arena.New(slotArenaBytes)

	slots := make([]activeSeq, cfg.MaxBatchSize)
	for i := range slots {
		slots[i] = activeSeq{
			state:      seqFree,
			blockTable: arena.AllocSlice[int32](slotArena, maxBlocksPerSeq),
			allTokens:  arena.AllocSlice[int](slotArena, maxSeq),
			logits:     slotArena.AllocFloat32(plan.VocabSize),
			sampler:    engine.NewSampler(slotArena, plan.VocabSize, cfg.BaseSeed+uint64(i)*10007),
		}
	}

	maxStepToks := cfg.ChunkedPrefillTokens + cfg.MaxBatchSize
	s := &Scheduler{
		eng:       eng,
		tok:       tok,
		cfg:       cfg,
		pagedPool: pagedPool,
		radixTree: radixTree,
		slotArena: slotArena,
		slots:     slots,
		batchBuf:  make([]engine.PagedTokenInput, 0, maxStepToks),
		batchMap:  make([]int, 0, maxStepToks),
		submitCh:  make(chan queuedReq, 256),
		stopCh:    make(chan struct{}),
		doneCh:    make(chan struct{}),
	}
	go s.runLoop()
	return s, nil
}

// Submit enqueues a generation request and returns a channel streaming TokenEvents.
func (s *Scheduler) Submit(req Request) (<-chan TokenEvent, error) {
	if len(req.PromptTokens) == 0 {
		return nil, fmt.Errorf("scheduler: empty prompt")
	}
	maxSeq := s.eng.Plan.MaxSeqLen
	if len(req.PromptTokens) >= maxSeq {
		return nil, fmt.Errorf("scheduler: prompt length %d exceeds max_seq %d", len(req.PromptTokens), maxSeq)
	}
	if req.MaxTokens <= 0 {
		req.MaxTokens = 128
	}
	if req.Ctx == nil {
		req.Ctx = context.Background()
	}
	streamCap := req.MaxTokens + 4
	if streamCap > 512 {
		streamCap = 512
	}
	ch := make(chan TokenEvent, streamCap)
	qr := queuedReq{
		id:     s.nextID.Add(1),
		req:    req,
		stream: ch,
		submit: time.Now(),
	}
	select {
	case <-s.stopCh:
		return nil, fmt.Errorf("scheduler: closed")
	case s.submitCh <- qr:
		s.totalReqs.Add(1)
		s.queuedReqs.Add(1)
		return ch, nil
	}
}

// Close gracefully shuts down the scheduler loop and waits for it to exit.
func (s *Scheduler) Close() {
	s.stopOnce.Do(func() {
		close(s.stopCh)
	})
	<-s.doneCh
}

// Stats returns a thread-safe snapshot of scheduler, RadixAttention, and PagedKV telemetry.
func (s *Scheduler) Stats() Stats {
	s.statMu.RLock()
	rtStats := s.radixTree.Stats()
	pgStats := s.pagedPool.Stats()
	s.statMu.RUnlock()
	return Stats{
		ActiveRequests:       s.activeReqs.Load(),
		QueuedRequests:       s.queuedReqs.Load(),
		TotalRequests:        s.totalReqs.Load(),
		CompletedRequests:    s.doneReqs.Load(),
		TotalSteps:           s.totalSteps.Load(),
		TotalPromptTokens:    s.totalPrompt.Load(),
		TotalCachedTokens:    s.totalCached.Load(),
		TotalGeneratedTokens: s.totalGen.Load(),
		Radix:                rtStats,
		Paged:                pgStats,
	}
}

// PagedPool returns the underlying physical KV page pool.
func (s *Scheduler) PagedPool() *kvcache.PagedPool { return s.pagedPool }

// RadixTree returns the underlying RadixAttention prefix tree.
func (s *Scheduler) RadixTree() *kvcache.RadixTree { return s.radixTree }

func (s *Scheduler) runLoop() {
	defer close(s.doneCh)
	var waiting []queuedReq

	for {
		activeCount := s.countActive()
		if activeCount == 0 && len(waiting) == 0 {
			// Idle cleanly with 0% CPU until a new request arrives or scheduler closes.
			select {
			case <-s.stopCh:
				return
			case qr := <-s.submitCh:
				waiting = append(waiting, qr)
			}
		}

		// Non-blocking drain of all newly arrived requests so concurrent bursts batch together immediately!
	drain:
		for {
			select {
			case <-s.stopCh:
				s.abortAll(waiting)
				return
			case qr := <-s.submitCh:
				waiting = append(waiting, qr)
			default:
				break drain
			}
		}

		// Cancel any active sequences whose caller context was cancelled.
		for i := range s.slots {
			sl := &s.slots[i]
			if sl.state != seqFree && sl.ctx.Err() != nil {
				s.finishSeq(sl, "cancelled", sl.ctx.Err(), false)
			}
		}

		// Admit waiting requests into free slots using RadixAttention prefix matching + LRU eviction.
		if len(waiting) > 0 {
			admitted := 0
			for admitted < len(waiting) {
				slotIdx := s.findFreeSlot()
				if slotIdx < 0 {
					break
				}
				qr := waiting[admitted]
				if qr.req.Ctx.Err() != nil {
					qr.stream <- TokenEvent{Done: true, FinishReason: "cancelled", Err: qr.req.Ctx.Err()}
					close(qr.stream)
					s.queuedReqs.Add(-1)
					s.doneReqs.Add(1)
					admitted++
					continue
				}
				if !s.tryAdmit(&s.slots[slotIdx], qr) {
					// Not enough KV pages yet; wait for an active sequence to free pages.
					break
				}
				s.queuedReqs.Add(-1)
				admitted++
			}
			if admitted > 0 {
				copy(waiting, waiting[admitted:])
				waiting = waiting[:len(waiting)-admitted]
			}
		}

		// Execute one continuous-batching iteration (mixed decode + chunked prefill).
		s.stepOnce()
	}
}

func (s *Scheduler) countActive() int {
	n := 0
	for i := range s.slots {
		if s.slots[i].state != seqFree {
			n++
		}
	}
	return n
}

func (s *Scheduler) findFreeSlot() int {
	for i := range s.slots {
		if s.slots[i].state == seqFree {
			return i
		}
	}
	return -1
}

func (s *Scheduler) ensureBlock(sl *activeSeq, logicalBlk int) bool {
	if logicalBlk < sl.numBlocks {
		return true
	}
	s.statMu.Lock()
	defer s.statMu.Unlock()
	for sl.numBlocks <= logicalBlk {
		if s.pagedPool.FreeBlocks() == 0 {
			if s.radixTree.EvictLRU(1) == 0 {
				return false
			}
		}
		blkID, ok := s.pagedPool.AllocBlock()
		if !ok {
			return false
		}
		sl.blockTable[sl.numBlocks] = blkID
		sl.numBlocks++
	}
	return true
}

func (s *Scheduler) tryAdmit(sl *activeSeq, qr queuedReq) bool {
	prompt := qr.req.PromptTokens
	pLen := len(prompt)
	totalPromptBlocks := (pLen + kvcache.PageBlockSize - 1) / kvcache.PageBlockSize

	s.statMu.Lock()
	matchedBlocks, radixNode := s.radixTree.MatchPrefix(prompt, sl.blockTable)
	needNew := totalPromptBlocks - matchedBlocks
	if needNew < 1 {
		needNew = 1
	}
	if s.pagedPool.FreeBlocks() < needNew {
		s.radixTree.EvictLRU(needNew - s.pagedPool.FreeBlocks())
	}
	if s.pagedPool.FreeBlocks() < needNew {
		// Roll back matched prefix refs & lock so caller can retry next step.
		s.radixTree.Unlock(radixNode)
		for b := 0; b < matchedBlocks; b++ {
			s.pagedPool.DecRef(sl.blockTable[b])
		}
		s.statMu.Unlock()
		return false
	}
	numBlks := matchedBlocks
	for numBlks < totalPromptBlocks {
		blkID, _ := s.pagedPool.AllocBlock()
		sl.blockTable[numBlks] = blkID
		numBlks++
	}
	s.statMu.Unlock()

	cachedToks := matchedBlocks * kvcache.PageBlockSize
	copy(sl.allTokens[:pLen], prompt)
	sl.id = qr.id
	sl.state = seqPrefill
	sl.ctx = qr.req.Ctx
	sl.stream = qr.stream
	sl.startTime = qr.submit
	sl.hasFirstTok = false
	sl.promptTokens = prompt
	sl.promptLen = pLen
	sl.prefillPos = cachedToks
	sl.cachedTokens = cachedToks
	sl.genCount = 0
	sl.maxTokens = qr.req.MaxTokens
	sl.seqLen = cachedToks
	sl.sample = qr.req.Sample
	sl.stopTokens = qr.req.StopTokens
	sl.radixNode = radixNode
	sl.numBlocks = numBlks

	s.activeReqs.Add(1)
	s.totalPrompt.Add(int64(pLen))
	s.totalCached.Add(int64(cachedToks))
	return true
}

func (s *Scheduler) stepOnce() {
	s.batchBuf = s.batchBuf[:0]
	s.batchMap = s.batchMap[:0]
	maxSeq := s.eng.Plan.MaxSeqLen

	// 1. Schedule 1 decode token for every running decode sequence (low inter-token latency!)
	for i := range s.slots {
		sl := &s.slots[i]
		if sl.state != seqDecode {
			continue
		}
		pos := sl.seqLen
		if pos >= maxSeq {
			s.finishSeq(sl, "length", nil, true)
			continue
		}
		logBlk := pos / kvcache.PageBlockSize
		if !s.ensureBlock(sl, logBlk) {
			// Out of KV pool memory for this sequence: end cleanly on length limit.
			s.finishSeq(sl, "length", nil, true)
			continue
		}
		s.batchBuf = append(s.batchBuf, engine.PagedTokenInput{
			TokenID:    sl.nextTok,
			Pos:        pos,
			BlockTable: sl.blockTable[:sl.numBlocks],
			WriteBlock: sl.blockTable[logBlk],
			WriteSlot:  pos % kvcache.PageBlockSize,
			WantLogits: true,
			OutLogits:  sl.logits,
		})
		s.batchMap = append(s.batchMap, i)
		sl.allTokens[pos] = sl.nextTok
		sl.seqLen = pos + 1
	}

	// 2. Fill remaining step budget with Chunked Prefill tokens from prefilling sequences!
	prefillBudget := s.cfg.ChunkedPrefillTokens
	for i := range s.slots {
		if prefillBudget <= 0 {
			break
		}
		sl := &s.slots[i]
		if sl.state != seqPrefill {
			continue
		}
		rem := sl.promptLen - sl.prefillPos
		take := rem
		if take > prefillBudget {
			take = prefillBudget
		}
		for k := 0; k < take; k++ {
			pos := sl.prefillPos + k
			logBlk := pos / kvcache.PageBlockSize
			isLast := (pos == sl.promptLen-1)
			var outLg []float32
			if isLast {
				outLg = sl.logits
			}
			s.batchBuf = append(s.batchBuf, engine.PagedTokenInput{
				TokenID:    sl.promptTokens[pos],
				Pos:        pos,
				BlockTable: sl.blockTable[:sl.numBlocks],
				WriteBlock: sl.blockTable[logBlk],
				WriteSlot:  pos % kvcache.PageBlockSize,
				WantLogits: isLast,
				OutLogits:  outLg,
			})
			s.batchMap = append(s.batchMap, i)
		}
		sl.prefillPos += take
		sl.seqLen = sl.prefillPos
		prefillBudget -= take
	}

	if len(s.batchBuf) == 0 {
		return
	}

	// 3. Execute ONE batched Paged forward pass across ALL decode + chunked-prefill tokens!
	s.eng.ForwardBatchPaged(s.pagedPool, s.batchBuf)
	s.totalSteps.Add(1)

	// 4. Sample and stream tokens immediately for every sequence that produced logits!
	now := time.Now()
	for bi, inp := range s.batchBuf {
		if !inp.WantLogits {
			continue
		}
		sl := &s.slots[s.batchMap[bi]]
		nextTok := sl.sampler.Sample(sl.logits, sl.sample, sl.allTokens[:sl.seqLen])
		sl.genCount++
		s.totalGen.Add(1)
		if !sl.hasFirstTok {
			sl.firstTokTime = now
			sl.hasFirstTok = true
		}

		isStop := s.isStopToken(sl, nextTok)
		isLen := sl.genCount >= sl.maxTokens || sl.seqLen >= maxSeq-1

		var text string
		if !isStop {
			text = string(s.tok.DecodeTokenBytes(nextTok))
		}

		if isStop || isLen {
			reason := "stop"
			if !isStop {
				reason = "length"
			}
			ev := TokenEvent{
				TokenID:          nextTok,
				Text:             text,
				Done:             true,
				FinishReason:     reason,
				PromptTokens:     sl.promptLen,
				CachedTokens:     sl.cachedTokens,
				CompletionTokens: sl.genCount,
				TTFTMs:           float64(sl.firstTokTime.Sub(sl.startTime).Microseconds()) / 1000.0,
				TotalMs:          float64(now.Sub(sl.startTime).Microseconds()) / 1000.0,
			}
			select {
			case sl.stream <- ev:
			default:
			}
			s.finishSeq(sl, "", nil, true)
		} else {
			ev := TokenEvent{
				TokenID:          nextTok,
				Text:             text,
				Done:             false,
				PromptTokens:     sl.promptLen,
				CachedTokens:     sl.cachedTokens,
				CompletionTokens: sl.genCount,
				TTFTMs:           float64(sl.firstTokTime.Sub(sl.startTime).Microseconds()) / 1000.0,
			}
			select {
			case sl.stream <- ev:
			default:
			}
			sl.nextTok = nextTok
			sl.state = seqDecode
		}
	}
}

func (s *Scheduler) isStopToken(sl *activeSeq, tok int) bool {
	if s.tok.IsStopToken(tok) {
		return true
	}
	for _, st := range sl.stopTokens {
		if tok == st {
			return true
		}
	}
	return false
}

func (s *Scheduler) finishSeq(sl *activeSeq, emitReason string, emitErr error, commitRadix bool) {
	if sl.state == seqFree {
		return
	}
	if emitReason != "" {
		now := time.Now()
		ttft := 0.0
		if sl.hasFirstTok {
			ttft = float64(sl.firstTokTime.Sub(sl.startTime).Microseconds()) / 1000.0
		}
		ev := TokenEvent{
			Done:             true,
			FinishReason:     emitReason,
			PromptTokens:     sl.promptLen,
			CachedTokens:     sl.cachedTokens,
			CompletionTokens: sl.genCount,
			TTFTMs:           ttft,
			TotalMs:          float64(now.Sub(sl.startTime).Microseconds()) / 1000.0,
			Err:              emitErr,
		}
		select {
		case sl.stream <- ev:
		default:
		}
	}
	close(sl.stream)

	s.statMu.Lock()
	if commitRadix && sl.seqLen >= kvcache.PageBlockSize {
		nComplete := sl.seqLen / kvcache.PageBlockSize
		if nComplete > sl.numBlocks {
			nComplete = sl.numBlocks
		}
		s.radixTree.Insert(sl.allTokens[:nComplete*kvcache.PageBlockSize], sl.blockTable[:nComplete])
	}
	s.radixTree.Unlock(sl.radixNode)
	for b := 0; b < sl.numBlocks; b++ {
		s.pagedPool.DecRef(sl.blockTable[b])
	}
	s.statMu.Unlock()

	sl.state = seqFree
	sl.stream = nil
	sl.promptTokens = nil
	sl.stopTokens = nil
	sl.radixNode = 0
	sl.numBlocks = 0
	s.activeReqs.Add(-1)
	s.doneReqs.Add(1)
}

func (s *Scheduler) abortAll(waiting []queuedReq) {
	for i := range s.slots {
		if s.slots[i].state != seqFree {
			s.finishSeq(&s.slots[i], "cancelled", fmt.Errorf("scheduler shutdown"), false)
		}
	}
	for _, qr := range waiting {
		qr.stream <- TokenEvent{Done: true, FinishReason: "cancelled", Err: fmt.Errorf("scheduler shutdown")}
		close(qr.stream)
		s.queuedReqs.Add(-1)
		s.doneReqs.Add(1)
	}
}
