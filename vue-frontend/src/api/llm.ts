import axios from 'axios'

const api = axios.create({
  baseURL: '/api',
  timeout: 30000
})

export interface LLMProvider {
  name: string
  base_url: string
  model: string
  api_key: string
  description: string
  needs_key: boolean
}

export interface LLMConfigResponse {
  provider: string
  is_enabled: boolean
  is_ready: boolean
  base_url: string
  model: string
  has_api_key: boolean
  providers: Record<string, LLMProvider>
}

export interface LLMConfigRequest {
  provider: string
  api_key?: string
  base_url?: string
  model?: string
}

export interface LLMTestResult {
  status: 'ok' | 'error' | 'mock'
  message: string
  response?: string
}

export interface ModelInfo {
  name: string
  size?: string | number
  modified_at?: string
}

export interface DetectResult {
  provider: string
  available: boolean
  models: ModelInfo[]
  message: string
}

export const llmApi = {
  getConfig: async (): Promise<LLMConfigResponse> => {
    const response = await api.get('/llm/config')
    return response.data
  },
  updateConfig: async (config: LLMConfigRequest): Promise<LLMConfigResponse> => {
    const response = await api.post('/llm/config', config)
    return response.data
  },
  testConnection: async (): Promise<LLMTestResult> => {
    const response = await api.get('/llm/test')
    return response.data
  },
  detectModels: async (provider: string, baseUrl?: string, apiKey?: string): Promise<DetectResult> => {
    const response = await api.post('/llm/detect-models', {
      provider,
      base_url: baseUrl || '',
      api_key: apiKey
    })
    return response.data
  }
}
