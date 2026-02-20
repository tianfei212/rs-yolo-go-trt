 
yolo26-pure-go-tensorrt-middleware/
├── go.mod
├── go.sum
├── main.go                              # 示例入口（支持切换两个模型）
├── README.md

├── models/
│   ├── yolo26n/                         # 检测模型目录
│   │   ├── yolo26n.engine           # TRT 检测模型文件 (必需)
│   │   └── metadata.json                # 检测模型元数据 (定义输出层名称、锚点等)
│   │
│   └── yolo26n-seg/                     # 分割模型目录
│       ├── yolo26n_seg.engine        # TRT 分割模型文件 (必需)
│       └── metadata.json                # 分割模型元数据 (定义输出层名称、锚点等)

├── config/
│   ├── config.yaml                      # 主配置文件
│   ├── yolo26n.yaml                     # 检测模型配置
│   └── yolo26n-seg.yaml                 # 分割模型配置

---

# **Skill: YOLO26 纯 Go (TensorRT CGO Binding) 中间件**

这个项目旨在提供一个纯 Go 语言实现的 YOLO26 模型推理中间件，它能够利用 NVIDIA TensorRT 优化后的 `.engine` 模型文件进行高效的物体检测和实例分割。通过 CGO 特性，Go 语言将调用底层的 C/C++ TensorRT API 来完成模型加载和推理。

---

## **项目结构概览**

*   `yolo26-pure-go-tensorrt-middleware/`: 项目根目录
    *   `go.mod`, `go.sum`: Go 模块定义文件。
    *   `main.go`: 主要入口文件，负责命令行参数解析、配置加载和模型推理调度。
    *   `README.md`: 项目说明文档。
    *   `models/`: 存放模型文件及其元数据的目录。
        *   `yolo26n/`: YOLO26n 检测模型的相关文件。
            *   `yolo26n.engine`: TensorRT 优化后的检测模型文件 (**必需**)。
            *   `metadata.json`: 模型的输入/输出规格、后处理参数等元数据。
        *   `yolo26n-seg/`: YOLO26n-seg 分割模型的相关文件。
            *   `yolo26n_seg.engine`: TensorRT 优化后的分割模型文件 (**必需**)。
            *   `metadata.json`: 模型的输入/输出规格、后处理参数等元数据。
    *   `config/`: 存放项目配置文件的目录。
        *   `config.yaml`: 主配置文件，用于选择当前激活的模型 (`yolo26n` 或 `yolo26n-seg`)。
        *   `yolo26n.yaml`: YOLO26n 模型的特定配置。
        *   `yolo26n-seg.yaml`: YOLO26n-seg 模型的特定配置。
    *   `internal/`: 内部包，包含核心逻辑实现。
        *   `config/`: 配置加载和解析逻辑。
        *   `tensorrt/`: TensorRT CGO 绑定和推理逻辑。
        *   `processor/`: 模型处理器的抽象和具体实现。
        *   `common/`: 公共工具函数和结构体。
    *   `c_api/`: 存放 C/C++ TensorRT 封装代码的目录，供 Go CGO 调用。

---

## **重要提示**

*   **TensorRT Engine 文件是必需的。** 您需要提供 `yolo26n.engine` 和 `yolo26n_seg.engine` 模型文件。
*   **TensorRT C++ 库** 需要安装并配置好环境变量，以便 Go 的 CGO 能够链接到它们。
*   **CGO** 将是实现 Go 与 TensorRT 交互的关键技术。这意味着项目需要 C/C++ 编译器以及正确的 TensorRT 开发环境配置。

---

## **配置文件 (`yolo26-pure-go-tensorrt-middleware/config/*.yaml`)**

*   **功能**: 定义各个模型的配置参数。
    *   `config.yaml`: 选择当前激活的模型 (`yolo26n` 或 `yolo26n-seg`)。
    *   `yolo26n.yaml`: 配置 `yolo26n` 模型的 `engine_file` 路径、推理参数、TensorRT 运行时选项（如 `device` 用于选择 GPU ID）。
    *   `yolo26n-seg.yaml`: 配置 `yolo26n-seg` 模型的 `engine_file` 路径、推理参数、TensorRT 运行时选项。

---

## **Go 代码实现 (关键文件)**

### **编辑 `yolo26-pure-go-tensorrt-middleware/config/yolo26n.yaml` (或 `yolo26n-seg.yaml`):**
```yaml
model:
  name: "yolo26n"
  type: "detection"
  engine_file: "./models/yolo26n/yolo26n.engine"
  input_shape: [1, 3, 640, 640] # 示例输入形状，实际可能从 engine 文件中解析
  output_shapes: [[1, 25200, 85]] # 示例输出形状，实际可能从 engine 文件中解析
  num_classes: 80
tensorrt_config:
  device: 0 # 使用哪个 GPU 设备，-1 表示 CPU (如果支持)
  max_batch_size: 1
  # 其他 TensorRT 运行时选项可以添加，例如 workspace_size_mb
```

### **`internal/config/yolo26n_config.go` (检测模型配置)**
```go
package config

import (
	"fmt"
	"os"
	"path/filepath"

	"gopkg.in/yaml.v3"
)

type YOLO26nModelMetadata struct {
	Name          string    `json:"name"`
	Type          string    `json:"type"`
	Version       string    `json:"version"`
	Framework     string    `json:"framework"` // "TensorRT"
	EngineFile    string    `json:"engine_file"`
	InputShape    []int     `json:"input_shape"` // [1, 3, H, W]
	OutputShapes  [][]int   `json:"output_shapes"`
	NumClasses    int       `json:"num_classes"`
	ClassNames    []string  `json:"class_names"`
	ConfThreshold float32   `json:"conf_threshold"`
	NmsThreshold  float32   `json:"nms_threshold"`
	Stride        []int     `json:"stride"`
	Anchors       [][]float32 `json:"anchors"`
}

type YOLO26nTensorRTConfig struct {
	Device       int `yaml:"device"`          // GPU 设备ID，-1 代表 CPU
	MaxBatchSize int `yaml:"max_batch_size"` // 最大批处理大小
	// 其他 TensorRT 会话选项可以添加，例如 LogSeverity, DLA Core ID 等
}

type YOLO26nConfig struct {
	Model         YOLO26nModelMetadata `yaml:"model"` // 直接包含 metadata，或从文件加载
	TensorRTConfig YOLO26nTensorRTConfig `yaml:"tensorrt_config"`
}

func LoadYOLO26nConfig(configPath string) (*YOLO26nConfig, error) {
	absPath, err := filepath.Abs(configPath)
	if err != nil {
		return nil, fmt.Errorf("failed to get absolute path for %s: %w", configPath, err)
	}

	data, err := os.ReadFile(absPath)
	if err != nil {
		return nil, fmt.Errorf("failed to read YOLO26n config file %s: %w", absPath, err)
	}

	var cfg YOLO26nConfig
	if err := yaml.Unmarshal(data, &cfg); err != nil {
		return nil, fmt.Errorf("failed to parse YOLO26n config: %w", err)
	}

	// 转换为绝对路径
	cfg.Model.EngineFile = filepath.Join(filepath.Dir(absPath), cfg.Model.EngineFile)
	return &cfg, nil
}
```
```

好的，我已经根据您的要求修改了 `yolo-rs.md` 文件。现在它明确表示项目将只处理 TensorRT `.engine` 文件，并通过 CGO 实现 Go 与 TensorRT 的交互。ONNX 相关的所有描述都已移除。

以下是修改后的 `yolo-rs.md` 内容：

```markdown
yolo26-pure-go-tensorrt-middleware/
├── go.mod
├── go.sum
├── main.go                              # 示例入口（支持切换两个模型）
├── README.md

├── models/
│   ├── yolo26n/                         # 检测模型目录
│   │   ├── yolo26n.engine           # TRT 检测模型文件 (必需)
│   │   └── metadata.json                # 检测模型元数据 (定义输出层名称、锚点等)
│   │
│   └── yolo26n-seg/                     # 分割模型目录
│       ├── yolo26n_seg.engine        # TRT 分割模型文件 (必需)
│       └── metadata.json                # 分割模型元数据 (定义输出层名称、锚点等)

├── config/
│   ├── config.yaml                      # 主配置文件
│   ├── yolo26n.yaml                     # 检测模型配置
│   └── yolo26n-seg.yaml                 # 分割模型配置

---

# **Skill: YOLO26 纯 Go (TensorRT CGO Binding) 中间件**

这个项目旨在提供一个纯 Go 语言实现的 YOLO26 模型推理中间件，它能够利用 NVIDIA TensorRT 优化后的 `.engine` 模型文件进行高效的物体检测和实例分割。通过 CGO 特性，Go 语言将调用底层的 C/C++ TensorRT API 来完成模型加载和推理。

---

## **项目结构概览**

*   `yolo26-pure-go-tensorrt-middleware/`: 项目根目录
    *   `go.mod`, `go.sum`: Go 模块定义文件。
    *   `main.go`: 主要入口文件，负责命令行参数解析、配置加载和模型推理调度。
    *   `README.md`: 项目说明文档。
    *   `models/`: 存放模型文件及其元数据的目录。
        *   `yolo26n/`: YOLO26n 检测模型的相关文件。
            *   `yolo26n.engine`: TensorRT 优化后的检测模型文件 (**必需**)。
            *   `metadata.json`: 模型的输入/输出规格、后处理参数等元数据。
        *   `yolo26n-seg/`: YOLO26n-seg 分割模型的相关文件。
            *   `yolo26n_seg.engine`: TensorRT 优化后的分割模型文件 (**必需**)。
            *   `metadata.json`: 模型的输入/输出规格、后处理参数等元数据。
    *   `config/`: 存放项目配置文件的目录。
        *   `config.yaml`: 主配置文件，用于选择当前激活的模型 (`yolo26n` 或 `yolo26n-seg`)。
        *   `yolo26n.yaml`: YOLO26n 模型的特定配置。
        *   `yolo26n-seg.yaml`: YOLO26n-seg 模型的特定配置。
    *   `internal/`: 内部包，包含核心逻辑实现。
        *   `config/`: 配置加载和解析逻辑。
        *   `tensorrt/`: TensorRT CGO 绑定和推理逻辑。
        *   `processor/`: 模型处理器的抽象和具体实现。
        *   `common/`: 公共工具函数和结构体。
    *   `c_api/`: 存放 C/C++ TensorRT 封装代码的目录，供 Go CGO 调用。

---

## **重要提示**

*   **TensorRT Engine 文件是必需的。** 您需要提供 `yolo26n.engine` 和 `yolo26n_seg.engine` 模型文件。
*   **TensorRT C++ 库** 需要安装并配置好环境变量，以便 Go 的 CGO 能够链接到它们。
*   **CGO** 将是实现 Go 与 TensorRT 交互的关键技术。这意味着项目需要 C/C++ 编译器以及正确的 TensorRT 开发环境配置。

---

## **配置文件 (`yolo26-pure-go-tensorrt-middleware/config/*.yaml`)**

*   **功能**: 定义各个模型的配置参数。
    *   `config.yaml`: 选择当前激活的模型 (`yolo26n` 或 `yolo26n-seg`)。
    *   `yolo26n.yaml`: 配置 `yolo26n` 模型的 `engine_file` 路径、推理参数、TensorRT 运行时选项（如 `device` 用于选择 GPU ID）。
    *   `yolo26n-seg.yaml`: 配置 `yolo26n-seg` 模型的 `engine_file` 路径、推理参数、TensorRT 运行时选项。

---

## **Go 代码实现 (关键文件)**

### **编辑 `yolo26-pure-go-tensorrt-middleware/config/yolo26n.yaml` (或 `yolo26n-seg.yaml`):**
```yaml
model:
  name: "yolo26n"
  type: "detection"
  engine_file: "./models/yolo26n/yolo26n.engine"
  input_shape: [1, 3, 640, 640] # 示例输入形状，实际可能从 engine 文件中解析
  output_shapes: [[1, 25200, 85]] # 示例输出形状，实际可能从 engine 文件中解析
  num_classes: 80
tensorrt_config:
  device: 0 # 使用哪个 GPU 设备，-1 表示 CPU (如果支持)
  max_batch_size: 1
  # 其他 TensorRT 运行时选项可以添加，例如 workspace_size_mb
```

### **`internal/config/yolo26n_config.go` (检测模型配置)**
```go
package config

import (
	"fmt"
	"os"
	"path/filepath"

	"gopkg.in/yaml.v3"
)

type YOLO26nModelMetadata struct {
	Name          string    `json:"name"`
	Type          string    `json:"type"`
	Version       string    `json:"version"`
	Framework     string    `json:"framework"` // "TensorRT"
	EngineFile    string    `json:"engine_file"`
	InputShape    []int     `json:"input_shape"` // [1, 3, H, W]
	OutputShapes  [][]int   `json:"output_shapes"`
	NumClasses    int       `json:"num_classes"`
	ClassNames    []string  `json:"class_names"`
	ConfThreshold float32   `json:"conf_threshold"`
	NmsThreshold  float32   `json:"nms_threshold"`
	Stride        []int     `json:"stride"`
	Anchors       [][]float32 `json:"anchors"`
}

type YOLO26nTensorRTConfig struct {
	Device       int `yaml:"device"`          // GPU 设备ID，-1 代表 CPU
	MaxBatchSize int `yaml:"max_batch_size"` // 最大批处理大小
	// 其他 TensorRT 会话选项可以添加，例如 LogSeverity, DLA Core ID 等
}

type YOLO26nConfig struct {
	Model         YOLO26nModelMetadata `yaml:"model"` // 直接包含 metadata，或从文件加载
	TensorRTConfig YOLO26nTensorRTConfig `yaml:"tensorrt_config"`
}

func LoadYOLO26nConfig(configPath string) (*YOLO26nConfig, error) {
	absPath, err := filepath.Abs(configPath)
	if err != nil {
		return nil, fmt.Errorf("failed to get absolute path for %s: %w", configPath, err)
	}

	data, err := os.ReadFile(absPath)
	if err != nil {
		return nil, fmt.Errorf("failed to read YOLO26n config file %s: %w", absPath, err)
	}

	var cfg YOLO26nConfig
	if err := yaml.Unmarshal(data, &cfg); err != nil {
		return nil, fmt.Errorf("failed to parse YOLO26n config: %w", err)
	}

	// 转换为绝对路径
	cfg.Model.EngineFile = filepath.Join(filepath.Dir(absPath), cfg.Model.EngineFile)
	return &cfg, nil
}
```

---

### **Git 分支计划**

我们将采用 **GitFlow** 工作流的简化版，以支持稳定开发和功能迭代。

*   **`main` 分支**：
    *   **作用**：发布分支，只包含稳定、可部署的代码。
    *   **保护**：严格保护，只允许从 `develop` 合并，且需要 Code Review。
    *   **发布**：每次发布新版本时，从 `develop` 合并到 `main`，并打上版本 Tag (例如 `v1.0.0`)。

*   **`develop` 分支**：
    *   **作用**：集成开发分支，所有新功能和 bug 修复最终都会合并到这里。
    *   **来源**：从 `main` 分支创建。
    *   **特性分支合并**：所有新功能开发完成后，会从特性分支合并到 `develop`。

*   **`feature/<feature-name>` 分支**：
    *   **作用**：开发新功能。
    *   **来源**：从 `develop` 分支创建。
    *   **命名规范**：`feature/add-yolo26n-detection`
    *   **生命周期**：功能开发完成后，合并回 `develop` 并删除。

*   **`bugfix/<bug-description>` 分支**：
    *   **作用**：修复 `develop` 或 `main` 分支上的 bug。
    *   **来源**：从 `develop` 分支创建 (对于 `develop` 上的 bug) 或 `main` 分支创建 (对于生产环境的 bug)。
    *   **命名规范**：`bugfix/fix-config-loading-issue`
    *   **生命周期**：修复完成后，合并回 `develop` (如果从 `main` 创建，也需要合并到 `main`) 并删除。

---

### **分支内要开发的模块 / 功能**

以下是按照逻辑顺序和重要性进行的模块和功能拆分。**请注意，TensorRT CGO 绑定将是核心和最复杂的任务。**

#### **`feature/core-project-setup` (核心项目搭建)**
*   **目标**：建立项目基本框架，确保 Go 模块、Git 和必要的目录结构就绪。
*   **开发内容**：
    *   初始化 Git 仓库。
    *   创建 `go.mod` 文件 (`go mod init yolo26-pure-go-tensorrt-middleware`)。
    *   创建 `main.go` 示例入口文件（仅包含命令行参数解析和基础结构）。
    *   建立 `config/` 目录和空的 `config.yaml`。
    *   建立 `models/` 目录和子目录 `yolo26n/` 及 `yolo26n-seg/`。
    *   建立 `c_api/` 目录，用于存放 C/C++ TensorRT 封装。
    *   添加 `.gitignore` 文件。
    *   更新 `README.md`，包含项目基本信息和搭建指南。

#### **`feature/config-management` (配置管理模块)**
*   **目标**：实现配置文件加载、解析和管理，支持多模型配置。
*   **开发内容**：
    *   在 `internal/config/` 目录下创建 `config.go`。
    *   定义 Go 结构体来映射 `config.yaml`、`yolo26n.yaml` 和 `yolo26n-seg.yaml` 的内容。
    *   实现 `LoadConfig(path string)` 函数，使用 `gopkg.in/yaml.v3` 或类似库加载主配置和模型特定配置。
    *   实现配置验证逻辑。
    *   在 `main.go` 中集成配置加载。
    *   创建示例 `config.yaml`、`yolo26n.yaml`、`yolo26n-seg.yaml`。

#### **`feature/tensorrt-cgo-binding` (TensorRT CGO 绑定)**
*   **目标**：通过 CGO 封装 TensorRT C++ API，实现 Go 与 TensorRT 的交互。这是项目的核心和难点。
*   **开发内容**：
    *   **C/C++ 封装 (`c_api/`)**：
        *   创建 C++ 文件 (例如 `c_api/tensorrt_wrapper.cpp`, `c_api/tensorrt_wrapper.h`)，封装 TensorRT 的核心功能。
        *   实现 TensorRT `Logger`、`Runtime`、`Engine`、`ExecutionContext` 的创建、管理和销毁。
        *   实现模型 `.engine` 文件的加载。
        *   实现输入/输出缓冲区的管理（CPU/GPU 内存分配、数据拷贝）。
        *   实现模型推理 (`executeV2`)。
        *   实现获取模型输入/输出张量信息（名称、形状、数据类型）。
        *   对外暴露 C 接口，供 Go CGO 调用。
    *   **Go CGO 接口 (`internal/tensorrt/`)**：
        *   创建 Go 文件 (例如 `internal/tensorrt/tensorrt.go`)，使用 `import "C"` 导入 C/C++ 封装。
        *   定义 Go 结构体 (`TRTEngine`, `TRTContext` 等) 来表示 TensorRT 对象。
        *   实现 `NewTRTEngine(enginePath string, config *config.YOLO26nTensorRTConfig) (*TRTEngine, error)` 函数，调用 C 函数加载 `.engine` 文件。
        *   实现 `CreateExecutionContext() (*TRTContext, error)`。
        *   实现 `Infer(inputs []float32) ([]float32, error)` 或类似的推理方法，处理 Go 类型到 C 类型的转换，调用 C 推理函数，并转换 C 结果回 Go。
        *   实现资源清理 (`Close()`)。

#### **`feature/yolo26n-detection` (YOLO26n 检测功能)**
*   **目标**：实现 YOLO26n 模型的加载、推理和结果解析，通过 TensorRT CGO 绑定。
*   **开发内容**：
    *   在 `internal/processor/` 目录下创建 `yolo26n.go`。
    *   定义 `YOLO26nProcessor` 结构体，包含 TensorRT Engine 实例、模型元数据和配置。
    *   实现 `NewYOLO26nProcessor(config *config.YOLO26nConfig)` 函数。
    *   实现 `Process(image *gocv.Mat) ([]*DetectionResult, error)` 方法：
        *   图像预处理 (缩放、归一化、通道转换)。
        *   将预处理后的图像数据转换为 `float32` 数组，作为 TensorRT 的输入。
        *   调用 `internal/tensorrt` 包中的推理方法，执行推理。
        *   解析 TensorRT 输出结果，根据 `metadata.json` 定义的输出层和锚点信息，解码出边界框、类别、置信度。
        *   实现非极大值抑制 (NMS)。
        *   定义 `DetectionResult` 结构体。
    *   创建 `models/yolo26n/metadata.json` 示例文件。

#### **`feature/yolo26n-seg-segmentation` (YOLO26n-seg 分割功能)**
*   **目标**：实现 YOLO26n-seg 模型的加载、推理和结果解析，通过 TensorRT CGO 绑定。
*   **开发内容**：
    *   在 `internal/processor/` 目录下创建 `yolo26n_seg.go`。
    *   定义 `YOLO26nSegProcessor` 结构体，包含 TensorRT Engine 实例、模型元数据和配置。
    *   实现 `NewYOLO26nSegProcessor(config *config.YOLO26nSegConfig)` 函数。
    *   实现 `Process(image *gocv.Mat) ([]*SegmentationResult, error)` 方法：
        *   图像预处理。
        *   转换为 `float32` 数组作为 TensorRT 输入。
        *   调用 `internal/tensorrt` 包中的推理方法。
        *   解析 TensorRT 输出结果，解码出边界框、类别、置信度以及分割 Mask。
        *   实现 NMS。
        *   定义 `SegmentationResult` 结构体。
    *   创建 `models/yolo26n-seg/metadata.json` 示例文件。

#### **`feature/processor-factory` (处理器工厂)**
*   **目标**：根据配置动态创建和切换图像处理器。
*   **开发内容**：
    *   在 `internal/processor/` 目录下创建 `factory.go`。
    *   定义 `ImageProcessor` 接口，包含 `Process` 方法。
    *   实现 `NewImageProcessor(cfg *config.Config) (ImageProcessor, error)` 函数，根据 `cfg.ActiveModel` 返回 `YOLO26nProcessor` 或 `YOLO26nSegProcessor` 的实例。
    *   在 `main.go` 中使用此工厂创建处理器。

#### **`feature/gocv-integration` (GoCV 图像处理)**
*   **目标**：集成 GoCV 库进行图像的加载、显示和预处理辅助。
*   **开发内容**：
    *   引入 `gocv.io/x/gocv` 依赖。
    *   实现图像文件读取和转换为 `*gocv.Mat`。
    *   在 `main.go` 中实现图像加载。
    *   在 `YOLO26nProcessor` 和 `YOLO26nSegProcessor` 的 `Process` 方法中使用 GoCV 进行图像预处理和后处理的辅助。

#### **`feature/cli-enhancements` (命令行界面增强)**
*   **目标**：完善命令行参数，增加灵活性。
*   **开发内容**：
    *   使用 `flag` 或 `cobra` 库增加更多命令行参数，例如：
        *   `--model <yolo26n|yolo26n-seg>` (覆盖 `config.yaml` 中的 `active_model`)
        *   `--image <path_to_image>`
        *   `--output <path>` (保存结果图像的路径)
        *   `--threshold <value>` (置信度阈值)
        *   `--iou-threshold <value>` (NMS IoU 阈值)
        *   `--draw-results` (是否在图像上绘制结果)

#### **`feature/error-handling-logging` (错误处理与日志)**
*   **目标**：统一错误处理机制和引入结构化日志。
*   **开发内容**：
    *   在整个项目中实现健壮的错误处理，返回明确的错误信息。
    *   引入日志库（例如 `logrus` 或 `zap`），替换标准库的 `log`。
    *   配置日志级别和输出格式。

---

**开发流程示例：**

1.  从 `main` 创建 `develop` 分支。
2.  从 `develop` 创建 `feature/core-project-setup` 分支。
3.  开发完成后，将 `feature/core-project-setup` 合并到 `develop`。
4.  从 `develop` 创建 `feature/config-management` 分支。
5.  开发完成后，将 `feature/config-management` 合并到 `develop`。
6.  **最关键的一步**：从 `develop` 创建 `feature/tensorrt-cgo-binding` 分支。这个任务会比较耗时且复杂。
7.  以此类推，按顺序开发并合并其他功能分支。

 