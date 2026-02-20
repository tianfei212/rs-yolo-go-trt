package types

// BBox 定义了标准的边界框结构
type BBox struct {
	XMin float32
	YMin float32
	XMax float32
	YMax float32
}

// ObjectInfo 定义了单个检测目标的通用信息
type ObjectInfo struct {
	ClassID    int     // 类别 ID
	ClassName  string  // 类别名称
	Confidence float32 // 置信度得分
	BBox       BBox    // 目标边界框
}

// MaskInfo 定义了实例分割任务中独有的掩码信息
type MaskInfo struct {
	ObjectInfo        // 嵌套基础的检测目标信息
	Mask       []byte // 二值化后的掩码像素数据
	MaskWidth  int    // 掩码宽度
	MaskHeight int    // 掩码高度
}

// DetectionResult 是检测模型 (yolo26n) 的标准返回结构
type DetectionResult struct {
	Objects         []ObjectInfo // 检测到的所有目标
	InferenceTimeMs int64        // 推理耗时 (毫秒)
}

// SegmentationResult 是分割模型 (yolo26n-seg) 的标准返回结构
type SegmentationResult struct {
	Masks           []MaskInfo // 分割出的所有目标及其掩码
	InferenceTimeMs int64      // 推理耗时 (毫秒)
}
