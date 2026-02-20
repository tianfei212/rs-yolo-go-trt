package config

// YOLO26nConfig 映射 configs/yolo26n.yaml
type YOLO26nConfig struct {
	Model    DetectionModelConfig `yaml:"model"`
	TensorRT TensorRTConfig       `yaml:"tensorrt"`
}

type DetectionModelConfig struct {
	Name          string   `yaml:"name"`
	Type          string   `yaml:"type"`
	EngineFile    string   `yaml:"engine_file"`
	InputName     string   `yaml:"input_name"`
	OutputNames   []string `yaml:"output_names"`
	InputShape    []int    `yaml:"input_shape"`
	OutputShapes  [][]int  `yaml:"output_shapes"`
	NumClasses    int      `yaml:"num_classes"`
	ConfThreshold float32  `yaml:"conf_threshold"`
	NMSThreshold  float32  `yaml:"nms_threshold"`
}

type TensorRTConfig struct {
	DeviceID      int   `yaml:"device_id"`
	WorkspaceSize int64 `yaml:"workspace_size"`
}
