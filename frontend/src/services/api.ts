
import axios from "axios";

const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000",
  timeout: 300000, // 5 minutes
});

// Uploaded document information
export interface UploadResponse {
  message?: string;
  filename: string;
  document_id: string;
  total_pages?: number;
  total_chunks: number;
}

// Document listing response
export interface DocumentsResponse {
  documents: UploadResponse[];
}

// Question response
export interface AskResponse {
  question: string;
  answer: string;
  sources: string[];
}

// Fetch documents already stored in the backend
export const getDocuments = async (): Promise<DocumentsResponse> => {
  const response = await api.get<DocumentsResponse>("/documents");

  console.log("Documents received from backend:", response.data);

  return response.data;
};

// Upload a new PDF
export const uploadPDF = async (
  file: File
): Promise<UploadResponse> => {
  const formData = new FormData();
  formData.append("file", file);

  const response = await api.post<UploadResponse>(
    "/upload",
    formData
  );

  return response.data;
};

// Ask a question about an uploaded document
export const askQuestion = async (
  question: string,
  documentId: string
): Promise<AskResponse> => {
  const response = await api.post<AskResponse>("/ask", {
    question,
    document_id: documentId,
  });

  return response.data;
};

export default api;
