import { createRouter, createWebHistory } from 'vue-router'

const routes = [
  { path: '/', name: 'Home', component: () => import('../App.vue') },
  { path: '/diagnosis', name: 'Diagnosis', component: () => import('../App.vue'), meta: { tab: 'diagnosis' } },
  { path: '/records', name: 'Records', component: () => import('../App.vue'), meta: { tab: 'records' } },
  { path: '/performance', name: 'Performance', component: () => import('../App.vue'), meta: { tab: 'performance' } },
  { path: '/settings', name: 'Settings', component: () => import('../App.vue'), meta: { tab: 'settings' } }
]

const router = createRouter({
  history: createWebHistory(),
  routes
})

export default router
