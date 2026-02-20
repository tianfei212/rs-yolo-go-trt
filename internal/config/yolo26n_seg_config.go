package config

// YOLO26nSegConfig 映射 configs/yolo26n-seg.yaml
type YOLO26nSegConfig struct {
	Model    SegmentationModelConfig `yaml:"model"`
	TensorRT TensorRTConfig          `yaml:"tensorrt"`
}

type SegmentationModelConfig struct {
	DetectionModelConfig `yaml:",inline"` // 继承检测的基础属性
	MaskThreshold        float32          `yaml:"mask_threshold"`
}
