package processor

// ImageProcessor 定义了视频流帧处理器的标准接口
type ImageProcessor interface {
	// Process 接收一帧原始像素数据 (如 BGR/RGB 格式的 []byte) 以及图像宽高
	// 返回值 interface{} 将在调用侧通过类型断言转为 *types.DetectionResult 或 *types.SegmentationResult
	Process(frameData []byte, width int, height int) (interface{}, error)

	// Close 释放底层 TensorRT 绑定的 CUDA 显存、Context 和 Engine 资源
	Close() error
}
