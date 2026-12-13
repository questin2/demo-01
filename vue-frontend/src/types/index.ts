export interface DiagnosisResult {
  label: string
  probability: number
  threshold: number
  is_positive: boolean | null
  risk_level: string
  explanation: string
  heatmap?: string
}

export interface ImageQuality {
  score: number
  level: string
  issues: string[]
  reliable: boolean
  details?: Record<string, unknown>
}

export interface ModelInfo {
  fusion_type: string
  fusion_description: string
  model_path: string
  num_labels: number
  label_cols: string[]
  image_encoder: string
  text_encoder: string
  image_size: number
  max_text_length: number
}

export interface DiagnosisResponseBody {
  results: DiagnosisResult[]
  positive_count: number
  summary: string
  image_quality?: ImageQuality
  fusion_type: string
  model_info?: ModelInfo
  disclaimer: string
}

export interface ChatMessage {
  role: 'user' | 'assistant'
  content: string
}

export interface ChatRequest {
  message: string
  history?: ChatMessage[]
}

export interface ChatResponseBody {
  reply: string
  history: ChatMessage[]
}

export interface ChatResponse extends ApiResponse<ChatResponseBody> {}

export interface DiagnosisResponse extends ApiResponse<DiagnosisResponseBody> {}

export interface ApiResponse<T> {
  code: number
  message: string
  data: T
}

export interface PageData<T> {
  records: T[]
  total: number
  size: number
  current: number
}

export interface Patient {
  id: number
  name: string
  gender: string
  age: number
  idCard: string
  phone: string
  createTime: string
  updateTime: string
}

export interface DiagnosisRecord {
  id: number
  patientId: number
  patientName: string
  imagePath: string
  imageUrl?: string
  resultsJson: string
  results?: DiagnosisResult[]
  status: string
  createTime: string
  createdAt?: string
  updateTime: string
}
