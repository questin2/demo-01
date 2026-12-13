<template>
  <div class="llm-config-container">
    <div class="config-header">
      <div class="header-content">
        <span class="config-icon">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>
          </svg>
        </span>
        <span class="config-title">大模型配置</span>
      </div>
      <div class="config-status" :class="statusClass">
        <span class="status-dot"></span>
        <span class="status-text">{{ statusText }}</span>
      </div>
    </div>

    <div class="config-body">
      <!-- 提供商选择 -->
      <div class="section">
        <label class="section-label">选择大模型提供商</label>
        <div class="provider-options">
          <button
            v-for="(info, key) in providers"
            :key="key"
            class="provider-card"
            :class="{ active: currentProvider === key }"
            @click="selectProvider(key)"
          >
            <div class="provider-radio">
              <span v-if="currentProvider === key" class="radio-inner"></span>
            </div>
            <div class="provider-info">
              <span class="provider-name">{{ info.name }}</span>
              <span class="provider-desc">{{ info.description }}</span>
            </div>
          </button>
        </div>
      </div>

      <!-- API 配置（mock 和 ollama 不需要 API Key） -->
      <div v-if="currentProvider !== 'mock'" class="section">
        <label class="section-label">连接配置</label>
        
        <div v-if="providers[currentProvider]?.needs_key" class="form-item">
          <label class="form-label">API Key</label>
          <el-input
            v-model="apiKey"
            type="password"
            placeholder="请输入 API Key"
            show-password
          />
        </div>

        <div class="form-row">
          <div class="form-item">
            <label class="form-label">Base URL</label>
            <el-input
              v-model="baseUrl"
              placeholder="API 基础地址"
            />
          </div>
          <div class="form-item">
            <label class="form-label">模型名称</label>
            <div class="model-input-wrapper">
              <el-input
                v-model="modelName"
                placeholder="模型名称"
                :readonly="detectedModels.length > 0"
              />
              <button
                class="detect-btn"
                :loading="detecting"
                @click="detectModels"
                :disabled="currentProvider === 'mock'"
              >
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                  <circle cx="12" cy="12" r="10"/>
                  <line x1="12" y1="16" x2="12" y2="12"/>
                  <line x1="12" y1="8" x2="12.01" y2="8"/>
                </svg>
                {{ detecting ? '检测中...' : '检测模型' }}
              </button>
            </div>
            
            <!-- 检测结果消息 -->
            <div v-if="detectMessage" class="detect-message" :class="detectedModels.length > 0 ? 'success' : 'error'">
              {{ detectMessage }}
            </div>
            
            <!-- 模型列表下拉 -->
            <div v-if="showModelDropdown && detectedModels.length > 0" class="model-dropdown">
              <div class="dropdown-header">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                  <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>
                </svg>
                <span>可用模型列表</span>
              </div>
              <div class="dropdown-list">
                <button
                  v-for="model in detectedModels"
                  :key="model.name"
                  class="dropdown-item"
                  :class="{ active: modelName === model.name }"
                  @click="selectModel(model.name)"
                >
                  <span class="model-name">{{ model.name }}</span>
                  <span v-if="model.size" class="model-size">{{ formatSize(model.size) }}</span>
                </button>
              </div>
            </div>
          </div>
        </div>

        <!-- Ollama 提示 -->
        <div v-if="currentProvider === 'ollama'" class="hint-card">
          <div class="hint-header">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <circle cx="12" cy="12" r="10"/>
              <path d="M12 16v-4M12 8h.01"/>
            </svg>
            <span class="hint-title">Ollama 本地部署提示</span>
          </div>
          <div class="hint-content">
            <p>1. 安装 Ollama: 访问 <a href="https://ollama.com" target="_blank">ollama.com</a> 下载安装</p>
            <p>2. 拉取模型: 在终端执行 <code>ollama pull qwen2.5:7b</code></p>
            <p>3. 启动服务: Ollama 默认监听 <code>http://localhost:11434</code></p>
            <p>4. 常用模型: qwen2.5:7b、llama3.1:8b、qwen2.5:14b 等</p>
          </div>
        </div>

        <!-- DeepSeek 提示 -->
        <div v-if="currentProvider === 'deepseek'" class="hint-card">
          <div class="hint-header">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <circle cx="12" cy="12" r="10"/>
              <path d="M12 16v-4M12 8h.01"/>
            </svg>
            <span class="hint-title">DeepSeek 配置提示</span>
          </div>
          <div class="hint-content">
            <p>1. 访问 <a href="https://platform.deepseek.com" target="_blank">platform.deepseek.com</a> 注册账号</p>
            <p>2. 在 API Keys 页面创建密钥</p>
            <p>3. 默认模型: deepseek-chat（V3）或 deepseek-reasoner（R1）</p>
          </div>
        </div>
      </div>

      <!-- Mock 模式提示 -->
      <div v-if="currentProvider === 'mock'" class="hint-card info">
        <div class="hint-header">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <circle cx="12" cy="12" r="10"/>
            <path d="M12 16v-4M12 8h.01"/>
          </svg>
          <span class="hint-title">模拟模式</span>
        </div>
        <div class="hint-content">
          <p>模拟模式无需配置 API 密钥，系统将使用内置的模拟数据生成诊断报告。</p>
          <p>如需使用真实 AI 辅助诊断，请选择其他提供商并配置连接信息。</p>
        </div>
      </div>

      <!-- 操作按钮 -->
      <div class="action-section">
        <el-button type="primary" :loading="saving" @click="saveConfig">
          {{ saving ? '保存中...' : '保存配置' }}
        </el-button>
        <el-button :loading="testing" @click="testConnection" :disabled="currentProvider === 'mock'">
          {{ testing ? '测试中...' : '测试连接' }}
        </el-button>
      </div>

      <!-- 测试结果 -->
      <div v-if="testResult" class="test-result" :class="testResult.status">
        <div class="test-header">
          <svg v-if="testResult.status === 'ok'" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <polyline points="20 6 9 17 4 12"/>
          </svg>
          <svg v-else width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <circle cx="12" cy="12" r="10"/>
            <line x1="15" y1="9" x2="9" y2="15"/>
            <line x1="9" y1="9" x2="15" y2="15"/>
          </svg>
          <span>{{ testResult.message }}</span>
        </div>
        <div v-if="testResult.response" class="test-response">
          AI 回复: {{ testResult.response }}
        </div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted, watch } from 'vue'
import { llmApi, type LLMProvider, type LLMTestResult, type DetectResult, type ModelInfo } from '@/api/llm'

const currentProvider = ref('mock')
const apiKey = ref('')
const baseUrl = ref('')
const modelName = ref('')
const providers = ref<Record<string, LLMProvider>>({})
const saving = ref(false)
const testing = ref(false)
const testResult = ref<LLMTestResult | null>(null)

const detectedModels = ref<ModelInfo[]>([])
const detecting = ref(false)
const detectMessage = ref('')
const showModelDropdown = ref(false)

const statusClass = computed(() => {
  if (currentProvider.value === 'mock') return 'mock'
  if (currentProvider.value === 'ollama') return baseUrl.value && modelName.value ? 'enabled' : 'warning'
  return apiKey.value && baseUrl.value && modelName.value ? 'enabled' : 'warning'
})

const statusText = computed(() => {
  if (currentProvider.value === 'mock') return '模拟模式'
  if (currentProvider.value === 'ollama') return baseUrl.value && modelName.value ? '已配置' : '未配置'
  return apiKey.value && baseUrl.value && modelName.value ? '已配置' : '未配置'
})

onMounted(async () => {
  await loadConfig()
})

const loadConfig = async () => {
  try {
    const response = await llmApi.getConfig()
    currentProvider.value = response.provider
    providers.value = response.providers
    
    // 优先使用后端返回的实际配置，如果为空才用预设默认值
    const preset = providers.value[currentProvider.value]
    if (preset) {
      baseUrl.value = response.base_url || preset.base_url
      modelName.value = response.model || preset.model
    }
    // 安全提示：API Key 仅由后端存储，前端不持久化
    if (response.has_api_key) {
      apiKey.value = ''
    }
  } catch (error) {
    // 静默失败，设置页不应阻断主流程
  }
}

const selectProvider = (key: string) => {
  currentProvider.value = key
  testResult.value = null
  detectedModels.value = []
  detectMessage.value = ''
  showModelDropdown.value = false
  
  if (providers.value[key]) {
    baseUrl.value = providers.value[key].base_url
    modelName.value = providers.value[key].model
    // 切换提供商时清空本地输入的 API Key，由后端统一管理
    apiKey.value = ''
  }
}

const saveConfig = async () => {
  saving.value = true
  testResult.value = null
  
  try {
    await llmApi.updateConfig({
      provider: currentProvider.value,
      api_key: apiKey.value || undefined,
      base_url: baseUrl.value || undefined,
      model: modelName.value || undefined,
    })
    // 安全：前端不持久化 API Key，仅由后端管理
    // 保存成功后清空本地输入，减少内存中密钥驻留时间
    apiKey.value = ''
    alert('配置保存成功！')
  } catch (error) {
    // 静默失败，设置页不应阻断主流程
    alert('配置保存失败，请重试')
  } finally {
    saving.value = false
  }
}

const testConnection = async () => {
  testing.value = true
  testResult.value = null
  
  try {
    await llmApi.updateConfig({
      provider: currentProvider.value,
      api_key: apiKey.value || undefined,
      base_url: baseUrl.value || undefined,
      model: modelName.value || undefined,
    })
    
    const result = await llmApi.testConnection()
    testResult.value = result
  } catch (error: any) {
    testResult.value = {
      status: 'error',
      message: `测试失败: ${error.message || '网络错误'}`
    }
  } finally {
    testing.value = false
  }
}

const detectModels = async () => {
  if (currentProvider.value === 'mock') return
  
  detecting.value = true
  detectedModels.value = []
  detectMessage.value = ''
  
  try {
    const result: DetectResult = await llmApi.detectModels(
      currentProvider.value,
      baseUrl.value,
      providers.value[currentProvider.value]?.needs_key ? apiKey.value : undefined
    )
    
    if (result.available && result.models.length > 0) {
      detectedModels.value = result.models
      detectMessage.value = result.message
      showModelDropdown.value = true
    } else {
      detectMessage.value = result.message
      showModelDropdown.value = false
    }
  } catch (error: any) {
    detectMessage.value = `检测失败: ${error.message || '网络错误'}`
    showModelDropdown.value = false
  } finally {
    detecting.value = false
  }
}

const selectModel = (model: string) => {
  modelName.value = model
  showModelDropdown.value = false
}

watch(currentProvider, () => {
  detectedModels.value = []
  detectMessage.value = ''
  showModelDropdown.value = false
})

const formatSize = (size: string | number): string => {
  try {
    const bytes = typeof size === 'number' ? size : parseInt(size)
    if (isNaN(bytes)) return String(size)
    if (bytes < 1024) return `${bytes} B`
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
    if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
    return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`
  } catch {
    return String(size)
  }
}
</script>

<style lang="scss" scoped>
.llm-config-container {
  display: flex;
  flex-direction: column;
  height: 100%;
  background: var(--color-bg-surface);
  border-radius: var(--radius-lg);
  overflow: hidden;
}

.config-header {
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

.config-icon {
  color: var(--color-accent);
}

.config-title {
  font-weight: var(--font-weight-semibold);
  font-size: var(--font-size-base);
  color: var(--color-text-primary);
}

.config-status {
  display: flex;
  align-items: center;
  gap: var(--spacing-xs);
  font-size: var(--font-size-xs);
  
  &.enabled {
    .status-dot { background-color: var(--color-success); }
    .status-text { color: var(--color-success); }
  }
  
  &.warning {
    .status-dot { background-color: var(--color-warning); }
    .status-text { color: var(--color-warning); }
  }
  
  &.mock {
    .status-dot { background-color: var(--color-text-muted); }
    .status-text { color: var(--color-text-muted); }
  }
  
  .status-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
  }
}

.config-body {
  flex: 1;
  overflow-y: auto;
  padding: var(--spacing-lg);
  display: flex;
  flex-direction: column;
  gap: var(--spacing-lg);
  max-width: 800px;
}

.section {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-sm);
}

.section-label {
  font-size: var(--font-size-sm);
  font-weight: var(--font-weight-medium);
  color: var(--color-text-secondary);
}

.provider-options {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-sm);
}

.provider-card {
  display: flex;
  align-items: center;
  gap: var(--spacing-md);
  padding: var(--spacing-md);
  background: var(--color-bg-secondary);
  border: 1px solid var(--color-border);
  border-radius: var(--radius-md);
  cursor: pointer;
  transition: all var(--transition-fast);
  text-align: left;
  
  &:hover {
    border-color: var(--color-accent);
    background: rgba(13, 148, 136, 0.04);
  }
  
  &.active {
    border-color: var(--color-accent);
    background: rgba(13, 148, 136, 0.06);
    
    .radio-inner {
      display: block;
    }
  }
}

.provider-radio {
  width: 18px;
  height: 18px;
  border: 2px solid var(--color-border);
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  
  .provider-card.active & {
    border-color: var(--color-accent);
  }
  
  .radio-inner {
    display: none;
    width: 10px;
    height: 10px;
    background: var(--color-accent);
    border-radius: 50%;
  }
}

.provider-info {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-xs);
}

.provider-name {
  font-size: var(--font-size-sm);
  font-weight: var(--font-weight-medium);
  color: var(--color-text-primary);
}

.provider-desc {
  font-size: var(--font-size-xs);
  color: var(--color-text-muted);
}

.form-item {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-xs);
}

.form-row {
  display: flex;
  gap: var(--spacing-md);
  
  .form-item {
    flex: 1;
  }
}

.form-label {
  font-size: var(--font-size-sm);
  color: var(--color-text-secondary);
}

.model-input-wrapper {
  display: flex;
  gap: var(--spacing-sm);
  
  .el-input {
    flex: 1;
  }
}

.detect-btn {
  display: flex;
  align-items: center;
  gap: var(--spacing-xs);
  padding: 0 var(--spacing-md);
  background: var(--color-bg-secondary);
  border: 1px solid var(--color-border);
  border-radius: var(--radius-sm);
  font-size: var(--font-size-sm);
  color: var(--color-text-secondary);
  cursor: pointer;
  transition: all var(--transition-fast);
  
  &:hover:not(:disabled) {
    border-color: var(--color-accent);
    color: var(--color-accent);
  }
  
  &:disabled {
    opacity: 0.5;
    cursor: not-allowed;
  }
  
  &.is-loading {
    opacity: 0.7;
  }
}

.detect-message {
  font-size: var(--font-size-xs);
  padding: var(--spacing-xs) var(--spacing-sm);
  border-radius: var(--radius-xs);
  margin-top: var(--spacing-xs);
  
  &.success {
    background: rgba(34, 197, 94, 0.08);
    color: var(--color-success);
  }
  
  &.error {
    background: rgba(239, 68, 68, 0.08);
    color: var(--color-error);
  }
}

.model-dropdown {
  margin-top: var(--spacing-sm);
  border: 1px solid var(--color-border);
  border-radius: var(--radius-md);
  background: var(--color-bg-page);
  overflow: hidden;
}

.dropdown-header {
  display: flex;
  align-items: center;
  gap: var(--spacing-xs);
  padding: var(--spacing-sm) var(--spacing-md);
  background: var(--color-bg-secondary);
  font-size: var(--font-size-xs);
  font-weight: var(--font-weight-medium);
  color: var(--color-text-secondary);
  border-bottom: 1px solid var(--color-border-light);
}

.dropdown-list {
  max-height: 200px;
  overflow-y: auto;
}

.dropdown-item {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: var(--spacing-sm) var(--spacing-md);
  width: 100%;
  text-align: left;
  background: none;
  border: none;
  cursor: pointer;
  transition: background var(--transition-fast);
  
  &:hover {
    background: rgba(13, 148, 136, 0.04);
  }
  
  &.active {
    background: rgba(13, 148, 136, 0.08);
    
    .model-name {
      color: var(--color-accent);
      font-weight: var(--font-weight-medium);
    }
  }
}

.model-name {
  font-size: var(--font-size-sm);
  color: var(--color-text-primary);
}

.model-size {
  font-size: var(--font-size-xs);
  color: var(--color-text-muted);
  font-family: var(--font-mono);
}

.hint-card {
  padding: var(--spacing-md);
  background: rgba(59, 130, 246, 0.06);
  border-radius: var(--radius-sm);
  border-left: 3px solid var(--color-info);
  
  &.info {
    background: rgba(100, 116, 139, 0.06);
    border-left-color: var(--color-text-muted);
  }
}

.hint-header {
  display: flex;
  align-items: center;
  gap: var(--spacing-xs);
  margin-bottom: var(--spacing-sm);
  color: var(--color-info);
  
  .hint-card.info & {
    color: var(--color-text-muted);
  }
}

.hint-title {
  font-size: var(--font-size-sm);
  font-weight: var(--font-weight-medium);
}

.hint-content {
  p {
    margin: var(--spacing-xs) 0;
    font-size: var(--font-size-xs);
    color: var(--color-text-secondary);
    line-height: 1.6;
  }
  
  a {
    color: var(--color-accent);
    text-decoration: none;
    
    &:hover {
      text-decoration: underline;
    }
  }
  
  code {
    padding: 2px 6px;
    background: var(--color-bg-page);
    border-radius: var(--radius-sm);
    font-size: var(--font-size-xs);
    color: var(--color-accent);
  }
}

.action-section {
  display: flex;
  gap: var(--spacing-md);
  padding-top: var(--spacing-md);
  border-top: 1px solid var(--color-border-light);
}

.test-result {
  padding: var(--spacing-md);
  border-radius: var(--radius-sm);
  
  &.ok {
    background: rgba(34, 197, 94, 0.08);
    color: var(--color-success);
  }
  
  &.error {
    background: rgba(239, 68, 68, 0.08);
    color: var(--color-error);
  }
  
  &.mock {
    background: rgba(100, 116, 139, 0.08);
    color: var(--color-text-muted);
  }
}

.test-header {
  display: flex;
  align-items: center;
  gap: var(--spacing-xs);
  font-size: var(--font-size-sm);
  font-weight: var(--font-weight-medium);
}

.test-response {
  margin-top: var(--spacing-sm);
  font-size: var(--font-size-xs);
  opacity: 0.8;
  line-height: 1.5;
}
</style>