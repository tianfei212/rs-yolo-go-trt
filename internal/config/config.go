package config

import (
	"fmt"
	"os"

	"gopkg.in/yaml.v3"
)

// AppConfig 映射 configs/config.yaml
type AppConfig struct {
	App             AppMeta              `yaml:"app"`
	ActiveProcessor string               `yaml:"active_processor"`
	Processors      map[string]Processor `yaml:"processors"`
}

type AppMeta struct {
	Name        string `yaml:"name"`
	Environment string `yaml:"environment"`
	LogLevel    string `yaml:"log_level"`
}

type Processor struct {
	ConfigPath string `yaml:"config_path"`
}

// LoadAppConfig 加载主配置
func LoadAppConfig(path string) (*AppConfig, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("failed to read app config file: %w", err)
	}

	var cfg AppConfig
	if err := yaml.Unmarshal(data, &cfg); err != nil {
		return nil, fmt.Errorf("failed to unmarshal app config: %w", err)
	}

	return &cfg, nil
}

// LoadYOLO26nConfig 加载检测模型配置
func LoadYOLO26nConfig(path string) (*YOLO26nConfig, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("failed to read yolo26n config: %w", err)
	}

	var cfg YOLO26nConfig
	if err := yaml.Unmarshal(data, &cfg); err != nil {
		return nil, fmt.Errorf("failed to unmarshal yolo26n config: %w", err)
	}
	return &cfg, nil
}

// LoadYOLO26nSegConfig 加载分割模型配置
func LoadYOLO26nSegConfig(path string) (*YOLO26nSegConfig, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("failed to read yolo26n-seg config: %w", err)
	}

	var cfg YOLO26nSegConfig
	if err := yaml.Unmarshal(data, &cfg); err != nil {
		return nil, fmt.Errorf("failed to unmarshal yolo26n-seg config: %w", err)
	}
	return &cfg, nil
}
