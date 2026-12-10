from transformers import AutoTokenizer
tokenizer=AutoTokenizer.from_pretrained("gpt2")
text=input("Enter a sentence: ") or "What is artificial intelligence?"
encoded_input=tokenizer(text,return_tensors="pt",add_special_tokens=True)
token_ids=encoded_input["input_ids"]
tokens=tokenizer.convert_ids_to_tokens(token_ids[0])
attention_mask=encoded_input["attention_mask"]
print("Original Sentence:",text)
print("Number of tokens:",len(tokens))
print("Tokens:",tokens)
print("Token IDs:",token_ids[0])
print("Attention Mask:",attention_mask[0])
