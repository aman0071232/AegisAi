"use client";

import { useCallback, useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import {
  Database, FileSpreadsheet, Cloud, HardDrive, Search, Plus,
  ArrowUpRight, Pencil, RefreshCw, ArrowLeft, Download, Trash2,
  AlertTriangle, CheckCircle2,
} from "lucide-react";
import { getAuthHeaders } from "@/lib/auth";

const API_BASE = (
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000"
).replace(/\/$/, "");

interface Dataset {
  id: number;
  name: string;
  file_name: string;
  created_at: string;
  storage: "cloud" | "local";
}

interface DatasetList {
  total: number;
  datasets: Dataset[];
  pending_cleanup: number;
}

interface CleanupResult {
  pending_cleanup: number | null;
  cleanup_complete: boolean;
  message: string;
}

interface DeleteResult extends CleanupResult {
  deleted: boolean;
  dataset_id: number;
  models_deleted: number;
  legacy_files_retained: number;
}

export default function MyDatasetsPage() {
  const router = useRouter();

  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [search, setSearch] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [pendingCleanup, setPendingCleanup] = useState<number | null>(0);
  const [editingId, setEditingId] = useState<number | null>(null);
  const [newName, setNewName] = useState("");
  const [busy, setBusy] = useState<string | null>(null);

  const request = useCallback(
    async (path: string, init: RequestInit = {}) => {
      const headers = new Headers(getAuthHeaders());
      new Headers(init.headers).forEach((value, key) => {
        headers.set(key, value);
      });

      const response = await fetch(API_BASE + path, {
        ...init,
        headers,
        cache: "no-store",
      });
      if (response.status === 401) {
        router.replace("/login");
        throw new Error("Your session has expired. Please log in again.");
      }
      if (!response.ok) {
        const body = await response.json().catch(() => null);
        throw new Error(
          typeof body?.detail === "string"
            ? body.detail
            : "Request failed (" + response.status + ")."
        );
      }
      return response;
    },
    [router]
  );

  const fetchDatasets = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const response = await request("/datasets");
      const result: DatasetList = await response.json();
      setDatasets(result.datasets);
      setPendingCleanup(result.pending_cleanup);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to load datasets.");
    } finally {
      setLoading(false);
    }
  }, [request]);

  useEffect(() => {
    void fetchDatasets();
  }, [fetchDatasets]);

  async function runAction(action: string, work: () => Promise<void>) {
    if (busy) return;
    setBusy(action);
    setError("");
    setNotice("");
    try {
      await work();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Something went wrong.");
    } finally {
      setBusy(null);
    }
  }

  async function renameDataset(id: number) {
    if (!newName.trim()) return;
    await runAction("rename-" + id, async () => {
      const response = await request("/datasets/" + id + "/name", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: newName.trim() }),
      });
      const result = await response.json();
      setDatasets((previous) =>
        previous.map((d) => d.id === id ? { ...d, name: result.name } : d)
      );
      setEditingId(null);
      setNotice("Dataset renamed.");
    });
  }

  async function downloadDataset(dataset: Dataset) {
    await runAction("download-" + dataset.id, async () => {
      const response = await request("/datasets/" + dataset.id + "/download");
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      // Prefer the original filename, never a path.
      link.download = dataset.file_name.split(/[\\/]/).pop() ||
        ("dataset-" + dataset.id);
      link.href = url;
      document.body.appendChild(link);
      link.click();
      link.remove();
      // Allow the browser to begin saving before releasing the blob.
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      setNotice("Dataset download started.");
    });
  }

  async function deleteDataset(dataset: Dataset) {
    if (busy) return;
    const confirmed = window.confirm(
      'Permanently delete "' + dataset.name + '"?\n\n' +
      "Its trained model records, cloud model files and monitoring history " +
      "will also be removed. Other independently saved datasets are not affected. " +
      "Legacy local files and report/conversation files are retained. " +
      "This cannot be undone."
    );
    if (!confirmed) return;

    await runAction("delete-" + dataset.id, async () => {
      const response = await request(
        "/datasets/" + dataset.id + "?confirm=true",
        { method: "DELETE" }
      );
      const result: DeleteResult = await response.json();
      setDatasets((previous) => previous.filter((d) => d.id !== dataset.id));
      if (editingId === dataset.id) setEditingId(null);
      setPendingCleanup(result.pending_cleanup);
      setNotice(
        result.message +
        (result.legacy_files_retained
          ? " Legacy local files were retained."
          : "")
      );
    });
  }

  async function retryCleanup() {
    await runAction("cleanup", async () => {
      const response = await request("/datasets/cleanup/retry", {
        method: "POST",
      });
      const result: CleanupResult = await response.json();
      setPendingCleanup(result.pending_cleanup);
      setNotice(result.message);
    });
  }

  const filteredDatasets = datasets.filter((dataset) =>
    (dataset.name + " " + dataset.file_name)
      .toLowerCase().includes(search.toLowerCase())
  );
  const cloudCount = datasets.filter((d) => d.storage === "cloud").length;
  const hasPendingCleanup = pendingCleanup === null || pendingCleanup > 0;
  const disabled = busy !== null || loading;

  return (
    <main className="min-h-screen bg-[#f1eee6] text-[#173b32]">
      <div className="mx-auto max-w-[1440px] px-6 py-10 lg:px-16">
        <button
          onClick={() => router.push("/")}
          className="mb-10 flex items-center gap-2 text-sm font-semibold"
        >
          <ArrowLeft size={17} /> Back to home
        </button>

        <div className="mb-12 flex flex-wrap items-end justify-between gap-6">
          <div>
            <p className="mb-3 text-xs font-bold uppercase tracking-[0.2em]">
              AegisAI · Data management
            </p>
            <h1
              className="text-5xl font-bold tracking-tight md:text-7xl"
              style={{ fontFamily: '"Space Grotesk", sans-serif' }}
            >
              My Datasets.
            </h1>
            <p className="mt-4 max-w-xl text-[#737a73]">
              Access and manage your saved datasets and continue your analysis.
            </p>
          </div>
          <button
            onClick={() => router.push("/")}
            className="flex items-center gap-3 bg-[#173b32] px-6 py-4 font-semibold text-white hover:bg-[#285448]"
          >
            <Plus size={20} /> Upload dataset
          </button>
        </div>

        <div className="mb-10 grid grid-cols-1 gap-4 md:grid-cols-3">
          {[
            { label: "Total datasets", value: datasets.length, icon: Database },
            { label: "Cloud datasets", value: cloudCount, icon: Cloud },
            { label: "Legacy local datasets", value: datasets.length - cloudCount, icon: HardDrive },
          ].map((item) => (
            <div key={item.label} className="border border-[#173b32]/15 bg-[#f8f6f0] p-7">
              <item.icon size={25} />
              <div className="mt-5 text-4xl font-bold">{item.value}</div>
              <div className="mt-2 text-sm text-[#737a73]">{item.label}</div>
            </div>
          ))}
        </div>

        {hasPendingCleanup && (
          <div role="status" className="mb-6 flex flex-wrap items-center justify-between gap-4 border border-amber-300 bg-amber-50 p-4 text-amber-900">
            <div className="flex items-start gap-3">
              <AlertTriangle size={20} className="mt-0.5 shrink-0" />
              <div>
                <p className="font-semibold">Cloud cleanup pending</p>
                <p className="mt-1 text-sm">
                  {pendingCleanup === null
                    ? "Cleanup status could not be verified."
                    : pendingCleanup + " cloud file(s) remain queued for deletion."}
                </p>
              </div>
            </div>
            <button
              disabled={disabled}
              onClick={retryCleanup}
              className="border border-amber-400 px-4 py-2 text-sm font-semibold disabled:opacity-50"
            >
              {busy === "cleanup" ? "Retrying..." : "Retry cleanup"}
            </button>
          </div>
        )}

        <div className="mb-6 flex items-center gap-4">
          <div className="flex flex-1 items-center gap-3 border border-[#173b32]/20 bg-[#f8f6f0] px-4 py-4">
            <Search size={20} />
            <input
              aria-label="Search datasets"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search datasets..."
              className="w-full bg-transparent outline-none"
            />
          </div>
          <button
            onClick={fetchDatasets}
            disabled={disabled}
            aria-label="Refresh datasets"
            className="border border-[#173b32]/20 p-4 hover:bg-[#e6e1d5] disabled:opacity-50"
          >
            <RefreshCw size={20} className={loading ? "animate-spin" : ""} />
          </button>
        </div>

        {error && (
          <div role="alert" className="mb-6 border border-red-300 bg-red-50 p-4 text-red-700">
            {error}
            <p className="mt-1 text-xs">Refresh the list if an operation was interrupted.</p>
          </div>
        )}
        {notice && !error && (
          <div role="status" className="mb-6 flex items-start gap-3 border border-[#173b32]/20 bg-[#f8f6f0] p-4 text-sm">
            <CheckCircle2 size={19} className="shrink-0" /> {notice}
          </div>
        )}

        {loading ? (
          <div className="py-24 text-center text-[#737a73]">Loading your datasets...</div>
        ) : filteredDatasets.length === 0 ? (
          <div className="border border-[#173b32]/15 py-24 text-center">
            <Database size={40} className="mx-auto mb-5" />
            <h2 className="text-xl font-semibold">No datasets found</h2>
            <p className="mt-3 text-[#737a73]">
              {search ? "Try a different search." : "Upload your first dataset to get started."}
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-5 md:grid-cols-2 xl:grid-cols-3">
            {filteredDatasets.map((dataset) => (
              <article key={dataset.id} className="flex min-w-0 flex-col border border-[#173b32]/15 bg-[#f8f6f0] p-6 transition hover:border-[#173b32]/50">
                <div className="flex items-center justify-between gap-3">
                  <div className="bg-[#c7f36b] p-3"><FileSpreadsheet size={25} /></div>
                  <span className="flex items-center gap-2 text-xs font-semibold uppercase">
                    {dataset.storage === "cloud" ? <><Cloud size={15} /> Cloud</> : <><HardDrive size={15} /> Local</>}
                  </span>
                </div>
                <div className="mt-6 text-xs text-[#737a73]">Dataset #{dataset.id}</div>
                {editingId === dataset.id ? (
                  <form
                    className="mt-3"
                    onSubmit={(e) => { e.preventDefault(); void renameDataset(dataset.id); }}
                  >
                    <input
                      aria-label="New dataset name"
                      value={newName}
                      maxLength={255}
                      onChange={(e) => setNewName(e.target.value)}
                      disabled={disabled}
                      className="w-full border border-[#173b32]/30 bg-white p-2 outline-none"
                    />
                    <div className="mt-3 flex gap-3">
                      <button
                        type="submit"
                        disabled={disabled || !newName.trim()}
                        className="bg-[#173b32] px-4 py-2 text-sm text-white disabled:opacity-50"
                      >
                        {busy === "rename-" + dataset.id ? "Saving..." : "Save"}
                      </button>
                      <button type="button" disabled={disabled} onClick={() => setEditingId(null)} className="text-sm">
                        Cancel
                      </button>
                    </div>
                  </form>
                ) : (
                  <h2 className="mt-2 break-words text-xl font-bold">{dataset.name}</h2>
                )}
                <p className="mt-2 truncate text-sm text-[#737a73]" title={dataset.file_name}>{dataset.file_name}</p>
                <p className="mt-4 text-xs text-[#737a73]">
                  {new Date(dataset.created_at).toLocaleDateString("en-IN")}
                </p>
                <div className="mt-auto pt-6">
                  <div className="border-t border-[#173b32]/15 pt-5">
                    <button
                      onClick={() => router.push("/workspace?id=" + dataset.id)}
                      disabled={disabled}
                      className="flex w-full items-center justify-between bg-[#173b32] px-4 py-3 text-sm font-semibold text-white hover:bg-[#285448] disabled:opacity-50"
                    >
                      Open workspace <ArrowUpRight size={17} />
                    </button>
                    <div className="mt-3 grid grid-cols-3 gap-2">
                      <button
                        disabled={disabled}
                        onClick={() => { setEditingId(dataset.id); setNewName(dataset.name); }}
                        className="flex min-w-0 flex-col items-center justify-center gap-2 border border-[#173b32]/20 p-2 text-xs hover:bg-[#c7f36b] disabled:opacity-50"
                      >
                        <Pencil size={17} /> Rename
                      </button>
                      <button
                        disabled={disabled}
                        onClick={() => downloadDataset(dataset)}
                        className="flex min-w-0 flex-col items-center justify-center gap-2 border border-[#173b32]/20 p-2 text-xs hover:bg-[#c7f36b] disabled:opacity-50"
                      >
                        <Download size={17} /> {busy === "download-" + dataset.id ? "Saving..." : "Download"}
                      </button>
                      <button
                        disabled={disabled}
                        onClick={() => deleteDataset(dataset)}
                        className="flex min-w-0 flex-col items-center justify-center gap-2 border border-[#903c32]/30 p-2 text-xs text-[#903c32] hover:bg-red-50 disabled:opacity-50"
                      >
                        <Trash2 size={17} /> {busy === "delete-" + dataset.id ? "Deleting..." : "Delete"}
                      </button>
                    </div>
                  </div>
                </div>
              </article>
            ))}
          </div>
        )}
      </div>
    </main>
  );
}
