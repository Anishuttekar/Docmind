
import { useEffect, useRef, useState } from "react";
import type { DragEvent } from "react";
import axios from "axios";
import { ArrowRight, Plus, X, FileText } from "lucide-react";

import {
  getDocuments,
  uploadPDF,
  askQuestion,
} from "./services/api";

import type {
  UploadResponse,
  AskResponse,
} from "./services/api";

import "./App.css";

interface AnswerItem {
  filename: string;
  answer: AskResponse;
}

function App() {
  const [question, setQuestion] = useState("");
  const [uploadedDocs, setUploadedDocs] = useState<UploadResponse[]>([]);
  const [selectedDocumentId, setSelectedDocumentId] = useState("all");
  const [answers, setAnswers] = useState<AnswerItem[]>([]);
  const [toast, setToast] = useState("");
  const [isDragging, setIsDragging] = useState(false);
  const [isLoading, setIsLoading] = useState(false);

  const fileInputRef = useRef<HTMLInputElement>(null);

  // Load existing documents
  useEffect(() => {
    const loadDocuments = async () => {
      try {
        const response = await getDocuments();
        setUploadedDocs(response.documents);
      } catch (error) {
        console.error("Document loading error:", error);
        setToast("Could not load existing documents. Check your backend.");
      }
    };

    void loadDocuments();
  }, []);

  // Upload PDFs
  const handleFiles = async (selectedFiles: FileList | File[]) => {
    const pdfFiles = Array.from(selectedFiles).filter(
      (file) =>
        file.type === "application/pdf" ||
        file.name.toLowerCase().endsWith(".pdf")
    );

    if (pdfFiles.length === 0) {
      setToast("Please select a valid PDF file.");
      return;
    }

    setIsLoading(true);
    setToast("");

    try {
      for (const file of pdfFiles) {
        setToast(`Uploading ${file.name}...`);

        try {
          const result = await uploadPDF(file);

          setUploadedDocs((previous) => {
            const exists = previous.some(
              (doc) => doc.document_id === result.document_id
            );

            return exists ? previous : [...previous, result];
          });
        } catch (error) {
          if (
            axios.isAxiosError(error) &&
            error.response?.status === 409
          ) {
            const response = await getDocuments();
            setUploadedDocs(response.documents);
            setToast(`${file.name} is already uploaded.`);
            continue;
          }

          throw error;
        }
      }

      setToast("Document list updated successfully.");
    } catch (error) {
      console.error("PDF upload error:", error);

      if (axios.isAxiosError(error)) {
        setToast(
          error.response?.data?.detail ||
          error.message ||
          "PDF upload failed."
        );
      } else {
        setToast("PDF upload failed. Please check your backend.");
      }
    } finally {
      setIsLoading(false);
    }
  };

  // Ask a question using the selected document(s)
  const sendMessage = async () => {
    if (isLoading) return;

    if (!question.trim()) {
      setToast("Please enter a question.");
      return;
    }

    if (uploadedDocs.length === 0) {
      setToast("Please upload a PDF before asking a question.");
      return;
    }

    const documentsToSearch =
      selectedDocumentId === "all"
        ? uploadedDocs
        : uploadedDocs.filter(
            (doc) => doc.document_id === selectedDocumentId
          );

    if (documentsToSearch.length === 0) {
      setToast("Please select a valid document.");
      return;
    }

    setIsLoading(true);
    setToast("");
    setAnswers([]);

    try {
      const results: AnswerItem[] = [];

      for (const document of documentsToSearch) {
        setToast(`Searching ${document.filename}...`);

        const result = await askQuestion(
          question.trim(),
          document.document_id
        );

        results.push({
          filename: document.filename,
          answer: result,
        });
      }

      setAnswers(results);
      setQuestion("");
      setToast("Your answer is ready.");
    } catch (error) {
      console.error("Question error:", error);

      if (axios.isAxiosError(error)) {
        setToast(
          error.response?.data?.detail ||
          error.message ||
          "Unable to get an answer."
        );
      } else {
        setToast("Something went wrong while answering your question.");
      }
    } finally {
      setIsLoading(false);
    }
  };

  // Handle drag and drop
  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);

    if (event.dataTransfer.files.length > 0) {
      void handleFiles(event.dataTransfer.files);
    }
  };

  // Remove document from current frontend list only
  const removeDocument = (documentId: string) => {
    setUploadedDocs((previous) =>
      previous.filter((doc) => doc.document_id !== documentId)
    );

    if (selectedDocumentId === documentId) {
      setSelectedDocumentId("all");
    }

    setAnswers([]);
  };

  return (
    <div
      className="app-shell"
      onDragOver={(event) => {
        event.preventDefault();
        setIsDragging(true);
      }}
      onDragLeave={(event) => {
        if (
          !event.currentTarget.contains(
            event.relatedTarget as Node | null
          )
        ) {
          setIsDragging(false);
        }
      }}
      onDrop={handleDrop}
    >
      <header className="brand">
        <div className="orb" aria-hidden="true">
          <span className="ring" />
          <span className="ring" />
          <span className="ring" />
          <span className="orbit">
            <span className="dot" />
          </span>
          <span className="core" />
        </div>

        <div className="brand-word">
          DocuM<span>i</span>nd
        </div>
      </header>

      <main className="stage">
        <h1 className="headline">
          DocuM<span className="accent">i</span>nd
        </h1>

        <p className="subtitle">
          Upload a PDF or ask a question — DocuMind takes it from there.
        </p>

        <div className={`composer ${isDragging ? "dragging" : ""}`}>
          <button
            className="plus-btn"
            type="button"
            title="Upload PDF"
            aria-label="Upload PDF"
            disabled={isLoading}
            onClick={() => fileInputRef.current?.click()}
          >
            <Plus />
          </button>

          <input
            className="question-input"
            type="text"
            placeholder="Ask something about your documents..."
            value={question}
            disabled={isLoading}
            onChange={(event) => setQuestion(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter") {
                void sendMessage();
              }
            }}
          />

          <button
            className="send-btn"
            type="button"
            title="Ask question"
            aria-label="Ask question"
            disabled={isLoading}
            onClick={() => void sendMessage()}
          >
            {isLoading ? "..." : <ArrowRight />}
          </button>
        </div>

        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,application/pdf"
          multiple
          hidden
          onChange={(event) => {
            if (event.target.files) {
              void handleFiles(event.target.files);
            }

            event.target.value = "";
          }}
        />

        <p className="hint">
          <kbd>Enter</kbd> to send &nbsp;·&nbsp; Drop PDF files anywhere
        </p>

        {/* Document selector */}
        {uploadedDocs.length > 0 && (
          <div className="document-selector">
            <label htmlFor="document-select">
              <FileText size={16} />
              Ask about:
            </label>

            <select
              id="document-select"
              value={selectedDocumentId}
              disabled={isLoading}
              onChange={(event) => {
                setSelectedDocumentId(event.target.value);
                setAnswers([]);
              }}
            >
              <option value="all">All documents</option>

              {uploadedDocs.map((document) => (
                <option
                  key={document.document_id}
                  value={document.document_id}
                >
                  {document.filename}
                </option>
              ))}
            </select>
          </div>
        )}

        {/* Uploaded documents */}
        {uploadedDocs.length > 0 && (
          <section className="results-section">
            <h2>Uploaded documents</h2>

            {uploadedDocs.map((document) => (
              <div
                className="document-item"
                key={document.document_id}
              >
                <FileText size={17} />

                <span>{document.filename}</span>

                <button
                  type="button"
                  title="Remove from current session"
                  aria-label={`Remove ${document.filename}`}
                  disabled={isLoading}
                  onClick={() =>
                    removeDocument(document.document_id)
                  }
                  style={{
                    marginLeft: "auto",
                    border: "none",
                    background: "transparent",
                    color: "inherit",
                    cursor: "pointer",
                  }}
                >
                  <X size={16} />
                </button>
              </div>
            ))}
          </section>
        )}

        {/* Answers */}
        {answers.length > 0 && (
          <section className="results-section">
            <h2>Answers</h2>

            {answers.map((item, index) => (
              <article className="answer-card" key={index}>
                <h3>{item.filename}</h3>

                <p>{item.answer.answer}</p>

                {item.answer.sources.length > 0 && (
                  <div className="sources">
                    <strong>Sources:</strong>{" "}
                    {item.answer.sources.join(", ")}
                  </div>
                )}
              </article>
            ))}
          </section>
        )}
      </main>

      {toast && (
        <div className="toast show" role="status">
          {toast}

          <button
            type="button"
            onClick={() => setToast("")}
            aria-label="Close notification"
          >
            ×
          </button>
        </div>
      )}
    </div>
  );
}

export default App;
