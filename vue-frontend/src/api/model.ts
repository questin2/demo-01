import axios from 'axios'

const api = axios.create({
  baseURL: '/api',
  timeout: 30000
})

export interface PerClassMetrics {
  AUC: number
  F1: number
  Accuracy: number
  Precision: number
  Recall: number
}

export interface ModelMetrics {
  macro_f1: number
  micro_f1: number
  macro_auc: number
  accuracy: number
  num_samples: number
  latency_ms: number
  gpu_memory_mb: number
  per_class: Record<string, PerClassMetrics>
  validation_source: string
}

export interface ModelInfo {
  name: string
  description: string
  value: number
}

export interface ModelPerformanceResponse {
  current: ModelMetrics
  comparisons: ModelInfo[]
}

export const modelApi = {
  getPerformance: async (): Promise<ModelPerformanceResponse> => {
    const response = await api.get('/model/performance')
    return response.data
  }
}
