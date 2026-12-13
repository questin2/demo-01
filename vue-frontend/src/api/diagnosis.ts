import axios from 'axios'
import type { ApiResponse, DiagnosisResponseBody, DiagnosisRecord, PageData } from '@/types'

const api = axios.create({
  baseURL: '/api',
  timeout: 180000
})

export const diagnosisApi = {
  predict: async (file: File, options?: { patientId?: number; generateHeatmap?: boolean }): Promise<DiagnosisResponseBody> => {
    const formData = new FormData()
    formData.append('file', file)
    if (options?.patientId) {
      formData.append('patientId', options.patientId.toString())
    }
    if (options?.generateHeatmap) {
      formData.append('generate_heatmap', 'true')
    }
    const response = await api.post('/diagnosis/predict', formData)
    return response.data
  },
  health: (): Promise<ApiResponse<string>> => {
    return api.get('/health')
  },
  getRecords: (options: { page: number; size: number; patientId?: number; status?: string; keyword?: string }): Promise<ApiResponse<PageData<DiagnosisRecord>>> => {
    const params: Record<string, number | string | undefined> = { page: options.page, size: options.size }
    if (options.patientId !== undefined) params.patientId = options.patientId
    if (options.status !== undefined) params.status = options.status
    if (options.keyword !== undefined) params.keyword = options.keyword
    return api.get('/records/page', { params })
  },
  getRecord: (id: number): Promise<ApiResponse<DiagnosisRecord>> => {
    return api.get(`/records/${id}`)
  },
  deleteRecord: (id: number): Promise<ApiResponse<void>> => {
    return api.delete(`/records/${id}`)
  }
}
