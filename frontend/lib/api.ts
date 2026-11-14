
import { getAuthHeaders } from "./auth";

const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

export interface DatasetUploadResponse {
  id: number;
  name: string;
  file_name: string;
  file_path: string;
}

export interface AgentRequest {
  question: string;
}

export interface AgentPlanStep {
  tool: string;
  columns: string[];
}

export interface AgentResult {
  step: number;
  tool: string;
  columns: string[];
  result: Record<string, unknown> | string;
}

export interface AgentResponse {
  dataset_id: number;
  question: string;
  plan: AgentPlanStep[];
  results: AgentResult[];
  last_tool: string | null;
  last_tool_result: Record<string, unknown> | string | null;
  answer: string | null;
  error: string | null;
}

// Upload dataset with JWT authentication
export async function uploadDataset(
  file: File
): Promise<DatasetUploadResponse> {
  const formData = new FormData();

  formData.append("file", file);

  const response = await fetch(
    `${API_BASE_URL}/datasets/upload`,
    {
      method: "POST",
      headers: {
        ...getAuthHeaders(),
      },
      body: formData,
    }
  );

  if (!response.ok) {
    const errorText = await response.text();

    throw new Error(
      `Dataset upload failed: ${errorText}`
    );
  }

  return response.json();
}

// Run AI agent with JWT authentication
export async function runAgent(
  datasetId: number,
  question: string
): Promise<AgentResponse> {
  const response = await fetch(
    `${API_BASE_URL}/datasets/${datasetId}/agent`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...getAuthHeaders(),
      },
      body: JSON.stringify({
        question,
      }),
    }
  );

  if (!response.ok) {
    const errorText = await response.text();

    throw new Error(
      `Agent request failed: ${errorText}`
    );
  }

  return response.json();
}
