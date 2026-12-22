
import { useEffect, useRef, useState } from "react";
import type { DragEvent } from "react";
import axios from "axios";
import {
  ArrowRight,
  Plus,
  X,
  LoaderCircle,
  FileText,
  Sparkles,
  ShieldCheck,
} from "lucide-react";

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
  const [answers, setAnswers] = useState<AnswerItem[]>([]);
  const [toast, setToast] = useState("");
  const [isDragging, setIsDragging] = useState(false);
  const [isLoading, setIsLoading] = useState(false);

  const fileInputRef = useRef<HTMLInputElement>(null);

  // Load documents from the current backend session
  useEffect(() => {
    const loadDocuments = async () => {
      try {
        const response = await getDocuments();
        setUploadedDocs(response.documents);
      } catch (error) {
        console.error("Document loading error:", error);
        setToast("Could not load documents. Check your backend.");
      }
    };

    void loadDocuments();
  }, []);

  // Upload PDF files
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

      setToast("Document uploaded successfully.");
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

  // Ask across all uploaded documents
  const sendMessage = async () => {
    if (isLoading) return;

    if (!question.trim()) {
      setToast("Please enter a question.");
      return;
    }

    if (uploadedDocs.length === 0) {
      setToast("Upload a PDF first using the + button.");
      return;
    }

    setIsLoading(true);
    setToast("");
    setAnswers([]);

    try {
      const results: AnswerItem[] = [];

      for (const document of uploadedDocs) {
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
      setToast("Answer ready.");
    } catch (error) {
      console.error("Question error:", error);

      if (axios.isAxiosError(error)) {
        setToast(
          error.response?.data?.detail ||
            error.message ||
            "Unable to get an answer."
        );
      } else {
        setToast("Something went wrong while answering.");
      }
    } finally {
      setIsLoading(false);
    }
  };

  // Drag and drop PDF upload
  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);

    if (event.dataTransfer.files.length > 0) {
      void handleFiles(event.dataTransfer.files);
    }
  };

  return (
    <div
      className={`app-shell ${isDragging ? "is-dragging" : ""}`}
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
      {/* Ocean background */}
      <div className="ocean-background" aria-hidden="true">
        <video
          className="ocean-video"
          autoPlay
          loop
          muted
          playsInline
          preload="auto"
        >
          <source src="/ocean-waves.mp4" type="video/mp4" />
        </video>

        <div className="ocean-overlay" />
      </div>

      {/* Minimal top navigation */}
      <header className="topbar">
        <a className="brand" href="/" aria-label="DocuMind home">
          <div className="brand-mark">
            <span className="brand-mark-ring" />
            <span className="brand-mark-core" />
          </div>

          <span className="brand-word">
            DocuM<span>i</span>nd
          </span>
        </a>
      </header>

      {/* Main interface */}
      <main className="main-content">
        <section className="hero-section">
          <h1 className="headline">
            Docu<span>Mind</span>
          </h1>
        </section>

        {/* Main question and upload bar */}
        <section className="workspace-composer">
          <div className={`composer ${isDragging ? "dragging" : ""}`}>
            <button
              className="attach-button"
              type="button"
              title="Upload PDF"
              aria-label="Upload PDF"
              disabled={isLoading}
              onClick={() => fileInputRef.current?.click()}
            >
              <Plus size={23} />
            </button>

            <input
              className="question-input"
              type="text"
              placeholder="Ask anything about your documents..."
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
              className="send-button"
              type="button"
              title="Ask question"
              aria-label="Ask question"
              disabled={isLoading}
              onClick={() => void sendMessage()}
            >
              {isLoading ? (
                <LoaderCircle className="spin" size={21} />
              ) : (
                <ArrowRight size={22} />
              )}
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
        </section>

        {/* Current session documents */}
        {uploadedDocs.length > 0 && (
          <section className="uploaded-documents">
            <div className="uploaded-documents-heading">
              <span>YOUR DOCUMENTS</span>
              <span>{uploadedDocs.length} uploaded</span>
            </div>

            <div className="uploaded-documents-list">
              {uploadedDocs.map((document) => (
                <div
                  className="uploaded-document-item"
                  key={document.document_id}
                >
                  <FileText size={15} />

                  <span className="uploaded-document-name">
                    {document.filename}
                  </span>

                  <span className="uploaded-document-status">
                    Available
                  </span>
                </div>
              ))}
            </div>
          </section>
        )}

        {/* Drag and drop feedback */}
        {isDragging && (
          <div className="drop-overlay">
            <Plus size={38} />
            <h2>Drop your PDFs here</h2>
          </div>
        )}

        {/* Answers appear only after asking a question */}
        {answers.length > 0 && (
          <section className="answers-panel">
            {answers.map((item, index) => (
              <article className="answer-card" key={index}>
                <div className="answer-source-file">
                  <FileText size={15} />
                  <span>{item.filename}</span>
                </div>

                <div className="answer-content">
                  <div className="answer-avatar">
                    <Sparkles size={17} />
                  </div>

                  <div className="answer-text">
                    <span className="answer-label">DOCUMIND</span>
                    <p>{item.answer.answer}</p>
                  </div>
                </div>

                {item.answer.sources.length > 0 && (
                  <div className="sources">
                    <div className="sources-heading">
                      <ShieldCheck size={15} />
                      <strong>SOURCES</strong>
                    </div>

                    <div className="source-tags">
                      {item.answer.sources.map((source, sourceIndex) => (
                        <span className="source-tag" key={sourceIndex}>
                          <FileText size={12} />
                          {source}
                        </span>
                      ))}
                    </div>
                  </div>
                )}
              </article>
            ))}
          </section>
        )}
      </main>

      {/* Notifications */}
      {toast && (
        <div className="toast show" role="status">
          <span className="toast-indicator" />
          <span>{toast}</span>

          <button
            type="button"
            onClick={() => setToast("")}
            aria-label="Close notification"
          >
            <X size={17} />
          </button>
        </div>
      )}
    </div>
  );
}

export default App;
