
from rag_service import stream_question

question = "What technologies were used in the Raseed project?"

print("\n========== DOCUMIND STREAMING TEST ==========\n")
print("Question:", question)
print("\nStreaming Answer:\n")

for chunk in stream_question(question):
    print(chunk, end="", flush=True)

print("\n\n============================================")
