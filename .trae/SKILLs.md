 

# YOLO26 Go TensorRT (Engine) 中间件开发指南

**重要提示：**

1. **TensorRT Engine 文件是必需的。** 本中间件仅支持直接加载 NVIDIA TensorRT 序列化后的 `.engine` 文件 (`yolo26n.engine` 和 `yolo26n-seg.engine`)。
2. **CUDA 与 TensorRT 环境依赖。** 由于直接运行 `.engine`，目标部署系统必须安装匹配版本的 NVIDIA GPU 驱动、CUDA Toolkit、cuDNN 以及 TensorRT C++ 库。Go 代码将通过 CGO 绑定调用底层的 TensorRT API 进行硬件加速推理。本方案不支持纯 CPU 部署。

---

### **Skill: YOLO26 Go (TensorRT Binding) 中间件**

### **功能说明**

本 Skill 提供了一个 Go 语言中间件，用于集成 YOLO26 检测模型 (`yolo26n`) 和 YOLO26 分割模型 (`yolo26n-seg`)。它利用 **Go 语言的 TensorRT 绑定** 直接加载和执行 `.engine` 格式的模型，实现极致的 GPU 加速推理。

**核心功能：**

1. **TRT 引擎管理**：反序列化 `.engine` 文件，创建 TensorRT Engine 和 Execution Context。
2. **GPU 内存管理**：管理 Host (CPU) 到 Device (GPU) 的内存分配与数据拷贝 (CUDA Memcpy)。
3. **图像预处理**：将 `gocv.Mat` 图像预处理为模型所需的输入格式（调整大小、归一化、NCHW 转换），并压入 CUDA 输入显存。
4. **推理**：通过 TensorRT Execution Context 执行异步或同步推理。
5. **推理结果后处理**：从 CUDA 输出显存拉取结果到 CPU，应用置信度阈值、NMS，并转换为 `types.DetectionResult` 或 `types.SegmentationResult`。
6. **资源管理**：确保 GPU 显存和 TensorRT 实例被安全释放。

---

### **完整目录架构**

```text
yolo26-go-trt-middleware/
├── go.mod
├── go.sum
├── main.go                              # 示例入口
├── README.md

├── models/
│   ├── yolo26n/                         # 检测模型目录
│   │   ├── yolo26n.engine               # TRT 检测模型文件 (必需)
│   │   └── metadata.json                # 检测模型元数据
│   │
│   └── yolo26n-seg/                     # 分割模型目录
│       ├── yolo26n_seg.engine           # TRT 分割模型文件 (必需)
│       └── metadata.json                # 分割模型元数据

├── configs/
│   ├── config.yaml                      # 主配置文件
│   ├── yolo26n.yaml                     # 检测模型配置
│   └── yolo26n-seg.yaml                 # 分割模型配置

├── internal/
│   ├── config/
│   │   ├── config.go                    # 主配置加载
│   │   ├── yolo26n_config.go            # 检测模型配置结构
│   │   └── yolo26n_seg_config.go        # 分割模型配置结构
│   │
│   ├── processor/
│   │   ├── interface.go                 # ImageProcessor 接口
│   │   ├── yolo26n_processor.go         # TRT 检测处理器实现
│   │   └── yolo26n_seg_processor.go     # TRT 分割处理器实现
│   │
│   └── types/
│       ├── results.go                   # 通用结果类型

```

---

### **文件功能说明**

#### **`models/yolo26n/metadata.json`** 和 **`models/yolo26n-seg/metadata.json`**

* **功能**: 存储 YOLO26 模型的元数据。这对于 TRT 推理分配显存大小和后处理解析至关重要。
* **示例元数据结构:**
```json
{
  "name": "YOLO26n",
  "type": "detection",
  "version": "1.0",
  "framework": "TensorRT",
  "engine_file": "yolo26n.engine",
  "input_name": "images",
  "output_names": ["output0"],
  "input_shape": [1, 3, 640, 640],
  "output_shapes": [[1, 25200, 85]],
  "num_classes": 80,
  "class_names": ["person", "bicycle", "car", "etc..."],
  "conf_threshold": 0.25,
  "nms_threshold": 0.45,
  "stride": [8, 16, 32]
}

```



#### **`config/yolo26n.yaml`** (检测模型配置)

```yaml
model:
  name: "yolo26n"
  type: "detection"
  engine_file: "../models/yolo26n/yolo26n.engine"
  input_name: "images"
  output_names: ["output0"]
  input_shape: [1, 3, 640, 640]
  output_shapes: [[1, 25200, 85]] 
  num_classes: 80
  conf_threshold: 0.25
  nms_threshold: 0.45

tensorrt:
  device_id: 0              # 指定运行的 GPU ID
  workspace_size: 1073741824 # 1GB 工作空间 (可选，用于反序列化时的限制)

```

---

### **Go 代码实现 (关键文件)**

*注：以下代码使用了伪包 `github.com/your-org/tensorrt-go` 代表你项目中实际使用的 Go-TRT 绑定库。*

#### **`internal/processor/yolo26n_processor.go` (TRT 检测模型处理器)**

```go
package processor

import (
	"fmt"
	"image"
	"log"
	"os"
	"time"

	"gocv.io/x/gocv"
	"yolo26-go-trt-middleware/internal/config"
	
	// 假设的 TensorRT Go 绑定库
	trt "github.com/your-org/tensorrt-go" 
)

type YOLO26nProcessor struct {
	engine       *trt.Engine
	context      *trt.ExecutionContext
	buffers      *trt.BufferManager // 管理 Host 和 Device 的内存映射
	config       *config.YOLO26nConfig
	name         string
	modelType    string
	inputShape   []int
}

// NewYOLO26nProcessor 创建并初始化 TRT 检测处理器
func NewYOLO26nProcessor(cfg *config.YOLO26nConfig) (*YOLO26nProcessor, error) {
	if cfg == nil || cfg.Model.EngineFile == "" {
		return nil, fmt.Errorf("invalid configuration or empty engine path")
	}

	if _, err := os.Stat(cfg.Model.EngineFile); os.IsNotExist(err) {
		return nil, fmt.Errorf("engine file not found: %s", cfg.Model.EngineFile)
	}

	// 初始化 TensorRT 运行时并设置 GPU
	trt.SetDevice(cfg.Tensorrt.DeviceID)

	// 从文件反序列化 Engine
	engine, err := trt.DeserializeEngineFromFile(cfg.Model.EngineFile)
	if err != nil {
		return nil, fmt.Errorf("failed to deserialize TRT engine: %w", err)
	}

	// 创建执行上下文
	context, err := engine.CreateExecutionContext()
	if err != nil {
		engine.Destroy()
		return nil, fmt.Errorf("failed to create execution context: %w", err)
	}

	// 分配 CUDA 显存和 Host 锁存 (Pinned Memory)
	buffers := trt.NewBufferManager(engine)

	processor := &YOLO26nProcessor{
		engine:     engine,
		context:    context,
		buffers:    buffers,
		config:     cfg,
		name:       "YOLO26n-TRT",
		modelType:  "detection",
		inputShape: cfg.Model.InputShape,
	}

	log.Printf("YOLO26n TRT processor initialized on GPU %d with engine: %s", cfg.Tensorrt.DeviceID, cfg.Model.EngineFile)
	return processor, nil
}

// Process 执行检测推理
func (p *YOLO26nProcessor) Process(img *gocv.Mat) (interface{}, error) {
	startTime := time.Now()

	// 步骤 1: 图像预处理并填充到 Host Buffer
	err := p.preprocess(img)
	if err != nil {
		return nil, fmt.Errorf("preprocess failed: %w", err)
	}

	// 步骤 2: 将输入数据从 CPU (Host) 拷贝到 GPU (Device)
	p.buffers.CopyInputToDevice()

	// 步骤 3: TensorRT 异步/同步执行推理
	err = p.context.ExecuteV2(p.buffers.GetDeviceBindings())
	if err != nil {
		return nil, fmt.Errorf("TRT inference execution failed: %w", err)
	}

	// 步骤 4: 将输出数据从 GPU (Device) 拷贝回 CPU (Host)
	p.buffers.CopyOutputToHost()

	// 步骤 5: 后处理
	detections, err := p.postProcess(img.Rows(), img.Cols())
	if err != nil {
		return nil, fmt.Errorf("postprocess failed: %w", err)
	}

	inferenceTime := time.Since(startTime).Milliseconds()

	result := &DetectionResult{
		Faces:           detections.Faces,
		Persons:         detections.Persons,
		InferenceTimeMs: inferenceTime,
	}

	return result, nil
}

// Close 释放 GPU 资源和 TRT 实例
func (p *YOLO26nProcessor) Close() error {
	if p.buffers != nil {
		p.buffers.Destroy() // 释放 CUDA 显存
	}
	if p.context != nil {
		p.context.Destroy()
	}
	if p.engine != nil {
		p.engine.Destroy()
	}
	return nil
}

// preprocess 图像预处理 (写入 Pinned Memory)
func (p *YOLO26nProcessor) preprocess(img *gocv.Mat) error {
	inputWidth := p.inputShape[3]
	inputHeight := p.inputShape[2]

	resized := gocv.NewMat()
	gocv.Resize(*img, &resized, image.Pt(inputWidth, inputHeight), 0, 0, gocv.InterpolationLinear)
	defer resized.Release()

	normalized := gocv.NewMat()
	resized.ConvertTo(&normalized, gocv.MatTypeCV32F)
	normalized.DivideScalar(gocv.NewScalar(255.0, 255.0, 255.0, 0), &normalized)
	defer normalized.Release()

	// 获取分配好的 Host Input Buffer 指针
	hostInputBuffer := p.buffers.GetHostBuffer(p.config.Model.InputName).([]float32)

	// HWC 转 NCHW 并写入 Buffer
	channels := make([]gocv.Mat, 3)
	gocv.Split(normalized, channels)

	idx := 0
	for c := 0; c < 3; c++ {
		for r := 0; r < inputHeight; r++ {
			for col := 0; col < inputWidth; col++ {
				hostInputBuffer[idx] = channels[c].GetFloatAt(r, col)
				idx++
			}
		}
		channels[c].Release()
	}

	return nil
}

// postProcess 后处理 TRT 输出
func (p *YOLO26nProcessor) postProcess(originalImgH, originalImgW int) (*DetectionResult, error) {
	// 从 Host Buffer 获取推理结果
	outputData := p.buffers.GetHostBuffer(p.config.Model.OutputNames[0]).([]float32)
	
	// ... (此处的解析边界框、置信度过滤、NMS 逻辑与原代码保持一致)
	// ... 
	
	result := &DetectionResult{
		Faces:   []FaceInfo{},
		Persons: []PersonInfo{},
	}
	return result, nil
}

```

---

### **环境与使用方法更新**

1. **准备 `.engine` 模型**: 确保您的 TensorRT 引擎文件已使用与部署目标服务器**完全相同的 TensorRT 版本和 GPU 架构**进行编译导出。
2. **配置依赖**: 目标机器必须安装 NVIDIA GPU 驱动、CUDA Toolkit (例如 11.8/12.x) 和 TensorRT (例如 8.6.x)。
3. **运行程序**: 使用 `go run main.go` 启动时，Go 程序将直接初始化 GPU 显存并加载引擎。如果遇到内存溢出，请检查 `workspace_size` 或主机的 GPU 显存余量。

 