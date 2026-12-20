//go:build !windows

package qnn

import "fmt"

var errUnsupported = fmt.Errorf("qnn: Qualcomm QNN HTP NPU backend is only supported on Windows ARM64/x64 hosts")

// Available reports whether a Qualcomm Hexagon NPU with QNN HTP is accessible on this host.
func Available() bool { return false }

// RPCMemAvailable reports whether Qualcomm FastRPC shared memory is available.
func RPCMemAvailable() bool { return false }

// Session is a stub on non-Windows hosts.
type Session struct{}

// Open returns an error on non-Windows hosts.
func Open(mode PowerMode) (*Session, error) { return nil, errUnsupported }

func (s *Session) PlatformInfo() PlatformInfo     { return PlatformInfo{} }
func (s *Session) PowerMode() PowerMode           { return PowerBurst }
func (s *Session) SetPowerMode(PowerMode) error   { return errUnsupported }
func (s *Session) Close()                         {}
func (s *Session) NewContext() (*Context, error)  { return nil, errUnsupported }
func (s *Session) LoadContextBinary([]byte) (*Context, error) {
	return nil, errUnsupported
}

// Context is a stub on non-Windows hosts.
type Context struct{}

func (c *Context) GetBinary() ([]byte, error)                     { return nil, errUnsupported }
func (c *Context) RetrieveGraph(string) (*Graph, error)           { return nil, errUnsupported }
func (c *Context) NewGraph(string, GraphConfig) (*Graph, error)   { return nil, errUnsupported }
func (c *Context) Close()                                         {}

// Tensor is a stub on non-Windows hosts.
type Tensor struct{ meta TensorMeta }

func (t Tensor) Meta() TensorMeta { return t.meta }

// Graph is a stub on non-Windows hosts.
type Graph struct{}

func (g *Graph) AddTensor(string, uint32, uint32, QuantParams, []uint32, []byte) (Tensor, error) {
	return Tensor{}, errUnsupported
}
func (g *Graph) AddNode(string, string, []ParamDesc, []Tensor, []Tensor) error { return errUnsupported }
func (g *Graph) Finalize() error                                               { return errUnsupported }

// ExecPlan is a stub on non-Windows hosts.
type ExecPlan struct{}

func NewExecPlan(*Graph, []TensorMeta, []TensorMeta) *ExecPlan { return &ExecPlan{} }
func (p *ExecPlan) EnableZeroCopy() bool                       { return false }
func (p *ExecPlan) IsZeroCopy() bool                           { return false }
func (p *ExecPlan) Close()                                     {}
func (p *ExecPlan) InputBuf(int) []byte                        { return nil }
func (p *ExecPlan) OutputBuf(int) []byte                       { return nil }
func (p *ExecPlan) NumInputs() int                             { return 0 }
func (p *ExecPlan) NumOutputs() int                            { return 0 }
func (p *ExecPlan) SetInputBuffer(int, []byte)                 {}
func (p *ExecPlan) SetOutputBuffer(int, []byte)                {}
func (p *ExecPlan) Run() error                                 { return errUnsupported }
