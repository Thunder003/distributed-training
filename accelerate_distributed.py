from accelerate import Accelerator
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, TaskType  # Add PEFT for LoRA
import torch

def main():
    accelerator = Accelerator()
    device = accelerator.device
    
    # Tokenizer (unchanged)
    tokenizer = AutoTokenizer.from_pretrained(
        "meta-llama/Meta-Llama-3-8B-Instruct",
        use_fast=True
    )
    tokenizer.pad_token = tokenizer.eos_token  # Set early to avoid warnings
    
    # Model: Add gradient_checkpointing and load in bf16
    model = AutoModelForCausalLM.from_pretrained(
        "meta-llama/Meta-Llama-3-8B-Instruct",
        torch_dtype=torch.bfloat16,
        # gradient_checkpointing=True,  # Key: Saves activation memory
    )
    model.gradient_checkpointing_enable()  # Key fix: Saves activation memory
    # LoRA Config: Only train adapters (r=16 is a good start; tune as needed)
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=16,  # Rank: Higher = more params, but more memory/quality
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]  # Llama-specific
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()  # Logs: ~1-2% trainable params
    
    # Dataset: Reduce max_length to save activations (optional but recommended)
    dataset = load_dataset(
        "wikitext",
        "wikitext-2-raw-v1",
        split="train"
    )
    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=256  # Reduced from 512
        )
    dataset = dataset.map(tokenize, batched=True)
    dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask"]
    )
    
    # Dataloader: batch_size=1 is fine; add num_workers=0 if CPU issues
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0  # Avoid multiprocessing OOM on CPU
    )
    
    # Optimizer: Now only on LoRA params (tiny!)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    
    # Prepare (unchanged)
    model, optimizer, dataloader = accelerator.prepare(
        model, optimizer, dataloader
    )
    
    model.train()
    for step, batch in enumerate(dataloader):
        outputs = model(
            **batch,
            labels=batch["input_ids"]
        )
        loss = outputs.loss
        accelerator.backward(loss)
        optimizer.step()
        optimizer.zero_grad()
        if accelerator.is_main_process and step % 10 == 0:
            print(f"Step {step} | Loss {loss.item()}")

if __name__ == "__main__":
    main()