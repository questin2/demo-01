import axios from 'axios'
import type { ApiResponse, ChatMessage, ChatResponseBody } from '@/types'

const api = axios.create({
  baseURL: '/api',
  timeout: 60000
})

export const chatApi = {
  sendMessage: async (message: string, history?: ChatMessage[]): Promise<ChatResponseBody> => {
    const response = await api.post('/chat/', {
      message,
      history
    })
    return response.data
  }
}
