
from rag_service import ask_question

question = "What technologies were used in the Raseed project?"

result = ask_question(question)

print("\n========== DOCUMIND RAG SERVICE ==========")

print("\nQuestion:")
print(result["question"])

print("\nAnswer:")
print(result["answer"])

print("\nSources:")

for source in result["sources"]:
    print(source)

print("\n==========================================")
