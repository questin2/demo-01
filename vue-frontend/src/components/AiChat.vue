<template>
  <div class="ai-chat-container">
    <div class="chat-header">
      <div class="header-content">
        <span class="chat-icon">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>
          </svg>
        </span>
        <span class="chat-title">AI 辅助诊断</span>
      </div>
      <div class="header-status" :class="{ connected: isConnected }">
        <span class="status-dot"></span>
        <span class="status-text">{{ isConnected ? '已连接' : '连接中' }}</span>
      </div>
    </div>

    <div class="chat-messages">
      <div
        v-for="message in messages"
        :key="message.id"
        class="message-item"
        :class="message.role"
      >
        <div class="message-avatar">
          <svg v-if="message.role === 'user'" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/>
            <circle cx="12" cy="7" r="4"/>
          </svg>
          <svg v-else width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <rect x="2" y="3" width="20" height="14" rx="2"/>
            <path d="M8 21h8M12 17v4"/>
          </svg>
        </div>
        <div class="message-content">
          <div class="message-text">{{ message.content }}</div>
          <div v-if="message.role === 'assistant' && message.isGenerating" class="message-loading">
            <span class="loading-dot"></span>
            <span class="loading-dot"></span>
            <span class="loading-dot"></span>
          </div>
        </div>
      </div>
      
      <div v-if="messages.length === 0" class="empty-chat">
        <span class="empty-icon">
          <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
            <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>
          </svg>
        </span>
        <span class="empty-title">AI 诊断助手</span>
        <span class="empty-desc">您可以询问关于胸部X光诊断的问题，我会为您提供专业的医学建议。</span>
        <div class="quick-questions">
          <button v-for="(q, idx) in quickQuestions" :key="idx" class="quick-btn" @click="sendQuickQuestion(q)">
            {{ q }}
          </button>
        </div>
      </div>
    </div>

    <div class="chat-input-area">
      <el-input 
        v-model="inputMessage" 
        placeholder="输入您的问题..." 
        class="chat-input"
        size="large"
        :disabled="isLoading"
        @keyup.enter="sendMessage"
      >
        <template #append>
          <el-button type="primary" :loading="isLoading" @click="sendMessage" :disabled="!inputMessage.trim()">
            发送
          </el-button>
        </template>
      </el-input>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted } from 'vue'
import { chatApi } from '@/api/chat'
import type { ChatMessage } from '@/types'

interface Message extends ChatMessage {
  id: string
  isGenerating?: boolean
}

const messages = ref<Message[]>([])
const inputMessage = ref('')
const isLoading = ref(false)
const isConnected = ref(true)

let messageCounter = 0

const generateId = () => {
  return `msg_${Date.now()}_${++messageCounter}`
}

const quickQuestions = [
  '什么是心影增大？',
  '肺炎的影像学特征是什么？',
  '胸腔积液和肺水肿有什么区别？',
  '如何解读胸部X光报告？'
]

onMounted(() => {
  messages.value = [
    {
      id: generateId(),
      role: 'assistant',
      content: '您好！我是您的AI诊断助手。我可以帮您解读胸部X光片的诊断结果，解释各类疾病的影像学特征，以及提供专业的医学建议。请问有什么我可以帮助您的？'
    }
  ]
})

const sendMessage = async () => {
  if (!inputMessage.value.trim() || isLoading.value) return

  const message = inputMessage.value.trim()
  inputMessage.value = ''

  messages.value.push({
    id: generateId(),
    role: 'user',
    content: message
  })

  isLoading.value = true

  const generatingMessage: Message = {
    id: generateId(),
    role: 'assistant',
    content: '',
    isGenerating: true
  }
  messages.value.push(generatingMessage)

  try {
    const history = messages.value.slice(0, -2).map(m => ({
      role: m.role,
      content: m.content
    }))

    const response = await chatApi.sendMessage(message, history)

    if (response && response.reply) {
      const lastMsg = messages.value[messages.value.length - 1]
      lastMsg.content = response.reply
      lastMsg.isGenerating = false
    } else {
      const lastMsg = messages.value[messages.value.length - 1]
      lastMsg.content = '抱歉，无法获取AI响应，请稍后重试。'
      lastMsg.isGenerating = false
    }
  } catch {
    const lastMsg = messages.value[messages.value.length - 1]
    lastMsg.content = '网络错误，请检查网络连接后重试。'
    lastMsg.isGenerating = false
  } finally {
    isLoading.value = false
  }
}

const sendQuickQuestion = (question: string) => {
  inputMessage.value = question
  sendMessage()
}
</script>

<style lang="scss" scoped>
.ai-chat-container {
  display: flex;
  flex-direction: column;
  height: 100%;
  background: var(--color-bg-surface);
  border-radius: var(--radius-lg);
  overflow: hidden;
  box-shadow: var(--color-shadow);
}

.chat-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: var(--spacing-md) var(--spacing-lg);
  background: var(--color-bg-card);
  border-bottom: 1px solid var(--color-border);
}

.header-content {
  display: flex;
  align-items: center;
  gap: var(--spacing-sm);
}

.chat-icon {
  color: var(--color-accent);
}

.chat-title {
  font-weight: var(--font-weight-semibold);
  font-size: var(--font-size-base);
  color: var(--color-text-primary);
}

.header-status {
  display: flex;
  align-items: center;
  gap: var(--spacing-xs);
  font-size: var(--font-size-xs);
  
  &.connected {
    .status-dot {
      background-color: var(--color-success);
    }
    .status-text {
      color: var(--color-success);
    }
  }
  
  .status-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background-color: var(--color-warning);
  }
  
  .status-text {
    color: var(--color-text-secondary);
  }
}

.chat-messages {
  flex: 1;
  overflow-y: auto;
  padding: var(--spacing-md);
  display: flex;
  flex-direction: column;
  gap: var(--spacing-md);
}

.message-item {
  display: flex;
  gap: var(--spacing-sm);
  animation: fadeIn 0.3s ease;
  
  &.user {
    flex-direction: row-reverse;
    
    .message-content {
      background: var(--color-accent);
      color: #ffffff;
      border-radius: var(--radius-md) 0 var(--radius-md) var(--radius-md);
    }
    
    .message-text {
      color: #ffffff;
    }
  }
  
  &.assistant {
    .message-content {
      background: var(--color-bg-card);
      border: 1px solid var(--color-border);
      border-radius: 0 var(--radius-md) var(--radius-md) var(--radius-md);
    }
  }
}

@keyframes fadeIn {
  from {
    opacity: 0;
    transform: translateY(10px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}

.message-avatar {
  flex-shrink: 0;
  width: 36px;
  height: 36px;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  
  & svg {
    width: 20px;
    height: 20px;
  }
  
  .user & {
    background: var(--color-accent);
    color: #ffffff;
  }
  
  .assistant & {
    background: var(--color-bg-secondary);
    color: var(--color-accent);
  }
}

.message-content {
  max-width: 80%;
  padding: var(--spacing-sm) var(--spacing-md);
}

.message-text {
  font-size: var(--font-size-sm);
  line-height: 1.6;
  color: var(--color-text-primary);
  white-space: pre-wrap;
}

.message-loading {
  display: flex;
  gap: 4px;
  margin-top: var(--spacing-xs);
  
  .loading-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--color-accent);
    animation: bounce 1.4s infinite ease-in-out both;
    
    &:nth-child(1) { animation-delay: -0.32s; }
    &:nth-child(2) { animation-delay: -0.16s; }
  }
}

@keyframes bounce {
  0%, 80%, 100% {
    transform: scale(0);
  }
  40% {
    transform: scale(1);
  }
}

.empty-chat {
  flex: 1;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: var(--spacing-md);
  color: var(--color-text-secondary);
}

.empty-icon {
  width: 64px;
  height: 64px;
  color: var(--color-border);
}

.empty-title {
  font-weight: var(--font-weight-semibold);
  font-size: var(--font-size-lg);
  color: var(--color-text-primary);
}

.empty-desc {
  font-size: var(--font-size-sm);
  text-align: center;
  max-width: 280px;
}

.quick-questions {
  display: flex;
  flex-wrap: wrap;
  gap: var(--spacing-sm);
  justify-content: center;
  margin-top: var(--spacing-md);
}

.quick-btn {
  padding: var(--spacing-xs) var(--spacing-sm);
  background: var(--color-bg-secondary);
  border: 1px solid var(--color-border);
  border-radius: var(--radius-sm);
  font-size: var(--font-size-xs);
  color: var(--color-text-secondary);
  cursor: pointer;
  transition: all var(--transition-fast);
  
  &:hover {
    background: var(--color-border);
    color: var(--color-text-primary);
  }
}

.chat-input-area {
  padding: var(--spacing-md);
  border-top: 1px solid var(--color-border);
  background: var(--color-bg-card);
}

.chat-input {
  --el-input-bg-color: var(--color-bg-secondary);
  --el-input-border-color: var(--color-border);
}
</style>