from llama_index.core import Settings

# Print the current active context window limit
print(f"Current Context Window: {Settings.context_window} tokens")