package processor

import (
	"gocv.io/x/gocv"
)

// ImageProcessor 定义了视频流帧处理器的标准接口
type ImageProcessor interface {
	// Process 接收一帧 gocv.Mat 图像，执行预处理、推理和后处理
	// 返回值 interface{} 将在调用侧通过类型断言转为 *types.DetectionResult 或 *types.SegmentationResult
	Process(img *gocv.Mat) (interface{}, error)

	// Close 释放底层 TensorRT 与 GPU 显存资源
	Close() error
}
