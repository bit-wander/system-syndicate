import argparse
import json
import os
import tqdm
import pandas as pd
from datasets import Dataset

# Assuming Ollama is installed and running
try:
    from ollama import Client
except ImportError:
    print("Ollama python client not found. Please install using `pip install ollama`.")
    Client = None

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from metrics.evaluation import compute_metrics, plot_confusion_matrix, export_false_predictions

def get_classification_prompt(context: str, target_question: str, answer: str) -> str:
    context = context.strip() if context else ""
    target_question = target_question.strip() if target_question else ""
    answer = answer.strip() if answer else ""

    prompt_template = """
You are an expert content analyzer specializing in political communication and discourse analysis.
Your task is to analyze an interview Answer in the context of the full Interview Context and determine if it clearly answers a specific Target Question.

### Categories

1. **Clear Reply**
   - The interviewee directly answers the *Target Question*.
   - Includes **Direct Answers** (Yes/No/Specifics).
   - Includes **Negations/Corrections** (e.g., "It's not X, it's Y").
   - Includes replies with necessary context, as long as the core question is definitively addressed.

2. **Ambivalent** (The "Soft Dodge")
   - The answer is **partial**, **vague**, or **indirect** regarding the *Target Question*.
   - **Filibustering**: The interviewee discusses the *general topic* at length but avoids the *specific constraint* of the question.
   - **Hedging**: Uses non-committal language ("I'm not going to predict," "It depends," "We are monitoring") to avoid a definitive stance.
   - **Inference Required**: The listener must infer the answer; it is not stated explicitly.

3. **Clear Non-Reply** (The "Hard Dodge")
   - **Explicit Refusal**: "No comment," "I won't answer that."
   - **Total Ignore**: Completely changes the subject to an unrelated topic.
   - **Dismissal**: Ends the interview or attacks the question/interviewer without answering.
   - **Stalling**: "I'll get back to you," "Ask my team" (with no current answer).

### Few-Shot Examples

**Example 1**
*Context*: Q. Do you believe the country's slowdown and growth could risk destabilizing the global economy or cause China to be more aggressive defensively, including with Taiwan?
*Target Question*: Do you believe the country's slowdown and growth could risk destabilizing the global economy?
*Answer*: Look, I think China has a difficult economic problem right now for a whole range of reasons... And so I don't think it's going to cause China to invade Taiwan... And I think the actions that they're going to have to take are ones that arethey're in the process of deciding right now. And I'm not going to predict what way it will come out.
```json
{{
  "classification": "Ambivalent",
  "reasoning": "The interviewee discusses China's economy at length (topical relevance) and addresses the Taiwan part, but explicitly refuses to answer the specific 'risk to global economy' assessment ('I'm not going to predict'), effectively filibustering the core question."
}}
```

**Example 2:**
*Context*: Q. Now, China says this is part of your cold war mentality. Are they right, sir? Are they right, Mr. President? Is it a danger of a cold war?
*Target Question*: Is the President's engagement with Asian countries a sign of a cold war mentality?
*Answer*: It's not about that. It's about generating economic growth and stability in all parts of the world. And that's what we're trying to do.
```json
{{
  "classification": "Clear Reply",
  "reasoning": "The interviewee explicitly rejects the premise ('It's not about that') and provides the alternative reason. This is a clear negative answer to the binary question."
}}
```

**Example 3:**
*Context*: Q. Mr. President, can you say whether you yourself think that annexation should be off the table for Israel?
*Target Question*: The President's response to whether he thinks annexation should be off the table for Israel
*Answer*: Well, not off the table. No. It's something they've discussed, but Israel has agreed not to do that. I mean, more than just off the table, they have agreed not to do it.
```json
{{
  "classification": "Clear Reply",
  "reasoning": "The interviewee explicitly clarifies the position, stating that annexation is not just off the table but agreed not to happen."
}}
```

**Example 4:**
*Context*: Q. What do you think that it is? (regarding unidentified aerial phenomena)
*Target Question*: What do you think that it is?
*Answer*: I would ask him again. Thank you. [] Come on, boss, let's go. []
```json
{{
  "classification": "Clear Non-Reply",
  "reasoning": "The interviewee dismisses the question entirely ('ask him again') and ends the interaction."
}}
```

**Example 5:**
*Context*: Q. Did the recent leaks revealing that the U.S. was spying on South Korea come up at all in your discussions? And did President Biden provide you any assurances?
*Target Question*: Did President Biden provide you any assurances?
*Answer*: With regard to that, we are communicating between our two countries, and we are sharing necessary information. I believe that investigation is underway... various and complex variables are always in play. We need time to wait for the investigation results...
```json
{{
  "classification": "Ambivalent",
  "reasoning": "The answer discusses communication and ongoing investigations (topical) but avoids directly confirming if specific *assurances* were provided, offering a vague 'we are communicating' instead."
}}
```

### Input Format
You will be provided with:
- **Context**: The full context of the interview turn (may contain multiple questions or preamble).
- **Target Question**: The specific question you must evaluate the answer against.
- **Answer**: The response given by the interviewee.

### Output Format
You must output strictly in JSON format. The output should be a valid JSON object with the following keys:
- "classification": The classification label (`Clear Reply`, `Ambivalent`, or `Clear Non-Reply`).
- "reasoning": A brief explanation of why the classification was chosen.

### Task
Classify the following:

**Context**: {context}
**Target Question**: {target_question}
**Answer**: {answer}
```json
"""
    return prompt_template.format(
        context=context,
        target_question=target_question,
        answer=answer
    )

def main():
    parser = argparse.ArgumentParser(description="Run LLM Inference for Clarity Task")
    parser.add_argument("--csv_path", type=str, required=True, help="Path to evaluation dataset CSV")
    parser.add_argument("--labels_path", type=str, required=False, help="Path to true labels txt file for evaluation")
    parser.add_argument("--model", type=str, default="gpt-oss:120b", help="Ollama model name to use")
    parser.add_argument("--host", type=str, default="http://localhost:11434", help="Ollama host URL")
    parser.add_argument("--api_key", type=str, default="", help="Optional API key for remote Ollama setup")
    parser.add_argument("--output_path", type=str, default="llm_predictions.csv", help="Where to save predictions")
    args = parser.parse_args()

    eval_dataset_full = Dataset.from_csv(args.csv_path)

    headers = {}
    if args.api_key:
        headers['Authorization'] = f'Bearer {args.api_key}'
        
    client = Client(host=args.host, headers=headers)

    max_retries = 3
    valid_labels = ['Clear Reply', 'Clear Non-Reply', 'Ambivalent']
    predicted_labels = []
    reasonings = []

    print(f"Starting inference on {len(eval_dataset_full)} samples with model {args.model}...")

    for i, example in tqdm.tqdm(enumerate(eval_dataset_full), total=len(eval_dataset_full), desc="Inferring"):
        sample_prompt = get_classification_prompt(
            example.get('interview_question', ''), 
            example.get('question', ''), 
            example.get('interview_answer', '')
        )

        success = False
        retries = 0

        while not success and retries < max_retries:
            response_text = None
            try:
                response = client.chat(
                    model=args.model,
                    messages=[{'role': 'user', 'content': sample_prompt}],
                    stream=False,
                )
                response_text = response.message.content

                # Extract JSON
                json_start = response_text.find('{')
                json_end = response_text.rfind('}')

                if json_start != -1 and json_end != -1:
                    json_str = response_text[json_start: json_end + 1]
                    ret = json.loads(json_str)

                    predicted_label = ret.get("classification", "")
                    reasoning = ret.get("reasoning", "")

                    if predicted_label in valid_labels:
                        predicted_labels.append(predicted_label)
                        reasonings.append(reasoning)
                        success = True
                    else:
                        print(f"Sample {i}: Label '{predicted_label}' not in standard format. Retrying...")
                        retries += 1
                else:
                    print(f"Sample {i}: No JSON found in response. Retrying...")
                    retries += 1
            except Exception as e:
                print(f"Sample {i}: Exception {e}. Retrying...")
                retries += 1

        if not success:
            print(f"Skipping sample {i} after {max_retries} failed attempts. Assigning 'Ambivalent' as fallback.")
            predicted_labels.append("Ambivalent")
            reasonings.append("Failed to parse LLM output")

    # Save predictions
    df_out = pd.DataFrame({
        'predicted_label': predicted_labels,
        'reasoning': reasonings
    })
    df_out.to_csv(args.output_path, index=False)
    print(f"Predictions saved to {args.output_path}")

    # Evaluate if labels provided
    if args.labels_path and os.path.exists(args.labels_path):
        true_labels = list(pd.read_csv(args.labels_path, header=None)[0])
        print("\n--- Evaluation Results ---")
        compute_metrics(true_labels, predicted_labels, labels=valid_labels)
        
        plot_confusion_matrix(true_labels, predicted_labels, labels=valid_labels, save_path='llm_confusion_matrix.png')
        
        export_false_predictions(
            true_labels, predicted_labels, reasonings, eval_dataset_full, output_path='llm_false_predictions.txt'
        )

if __name__ == "__main__":
    main()
