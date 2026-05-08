/**
 * API Service for AzureRAG Backend
 */
import axios from 'axios';

const API_BASE = '/api/v1';

export interface Message {
  role: 'user' | 'assistant';
  content: string;
}

export interface ChatRequest {
  query: string;
  conversation_history?: Message[];
  use_cache?: boolean;
}

export interface ChatResponse {
  response: string;
  sources: Array<{
    filename?: string;
    doc_id: string;
    chunk_index: number;
  }>;
  cached: boolean;
}

export interface DocumentUploadResponse {
  doc_id: string;
  filename: string;
  chunks_count: number;
  status: string;
}

export interface HealthResponse {
  status: string;
  vector_store_size: number;
  cache_size: number;
}

const api = axios.create({
  baseURL: API_BASE,
  headers: {
    'Content-Type': 'application/json',
  },
});

// Chat API
export const chatApi = {
  ask: async (request: ChatRequest): Promise<ChatResponse> => {
    const response = await api.post('/chat/ask', request);
    return response.data;
  },

  clearCache: async (): Promise<{ status: string }> => {
    const response = await api.post('/chat/clear-cache');
    return response.data;
  },

  health: async (): Promise<HealthResponse> => {
    const response = await api.get('/chat/health');
    return response.data;
  },
};

// Documents API
export const documentsApi = {
  upload: async (file: File): Promise<DocumentUploadResponse> => {
    const formData = new FormData();
    formData.append('file', file);
    const response = await api.post('/documents/upload', formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    });
    return response.data;
  },

  list: async (): Promise<string[]> => {
    const response = await api.get('/documents/');
    return response.data;
  },

  delete: async (filename: string): Promise<{ status: string; filename: string }> => {
    const response = await api.delete(`/documents/${filename}`);
    return response.data;
  },

  rebuildIndex: async (): Promise<{ status: string; chunks_count: number }> => {
    const response = await api.post('/documents/rebuild-index');
    return response.data;
  },
};

// General API
export const generalApi = {
  health: async (): Promise<{
    message: string;
    docs: string;
    vector_store_size: number;
  }> => {
    const response = await api.get('/');
    return response.data;
  },
};

export default api;
