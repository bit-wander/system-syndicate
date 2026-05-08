============================================================================ 
SemEval 2026 Reviews for Submission #388
============================================================================ 

Title: Sentiment Syndicate at SemEval-2026 Task 6: Reframing Political Questionâ€“Answer Interactions via Natural Language Inference for Clarity Level Classification
Authors: Rafi Rafsan


============================================================================
                            REVIEWER #1
============================================================================

---------------------------------------------------------------------------
Reviewer's Scores
---------------------------------------------------------------------------
                   Appropriateness (1-5): 5
                           Clarity (1-5): 3
      Originality / Innovativeness (1-5): 3
           Soundness / Correctness (1-5): 3
             Meaningful Comparison (1-5): 2
                      Thoroughness (1-5): 3
                    Recommendation (1-5): 3
               Reviewer Confidence (1-5): 5

Detailed Comments
---------------------------------------------------------------------------
The paper presents three well motivated approaches to the task: RoBERTa-base fine-tuning, an NLI reduction using longformer, and zero-shot classification with an LLM. The NLI reduction in particular is a strong idea. However, there are clarity issues and experimental confounds that currently make this a borderline submission. I believe the paper could be strengthened substantially before the camera-ready with moderate effort if the authors address the points below.

Strengths:

- The use of longformer, given long context requirements, is well motivated.
- Reducing the direct-clarity task to an NLI problem is a coherent and sensible approach which leverages strong benchmarks from other NLP domains (simple yet strong idea).
- The effort taken to generate a natural language justification for classification results in the zero-shot setting is admirable and could indeed help with interpretability.
- Provides code release.
- Title format correct (confirmation as requested in review form).

Suggestions / weaknesses:

- For this task, there was a public QEvasion dataset on HuggingFace consisting of 3,448 training instances and 308 test instances. In addition, for the evaluation on CodaBench, there was a hidden test set with 237 instances. The authors combined the public train and test splits into a single pool and then split 80/20 for validation set. This is not unsound, however, it means there are effectively two â€˜validation' sets (i) one, computed from this single merged pool, and (ii) one that is marked in Table 1 as â€˜dev' which is in fact the public HF test set. This could be made clearer by having Table 1 report train as the 80% portion of single pool as described in 5.1 (so 3,004 instances) and the â€˜dev' report as the 20% portion (752 instances) and then the Test set as is (hidden test set with 237 instances). I would further add a disclaimer that your training data isn't in line with the official public HF train split for comparability reasons.
- In 4.1, the authors specify the original interview question is provided first in the input representation to subsequent encoders. This is in addition to the answer and the subquestion. However, the task organisers annotated clarity and evasion labels on subquestions, not full questions (which related to many dataset instances in QEvasion at once). While this may indeed be useful context - as it is prepended first to the input, it is likely to cause truncation and cut off the subquestion, and in some cases the entire answer as well due to its length (as described in task paper). While this length can be captured through the use of LongFormer for NLI portion, it does mean any baselines from classic RoBERTa variants with max sequence limits of 512 tokens may have been unfairly represented.
- The paper states â€˜To maintain analytical transparency, the collate_fn was designed to flag truncated samples, enabling parity analysis between truncated and non-truncated instances.' - yet, no such truncation analysis was provided (6.3 does not go far enough regarding this). This would be especially insightful given above point.
- For RoBERTa-base, the reported learning rate is 1e-5. While this is not inherently problematic, the commonly used default is 2e-5. This raises the question of whether a hyperparameter sweep was conducted to tune this value. If so, it would be helpful to report this in the paper, particularly since the learning rate appears to differ between DSC and NLI (a potential confound).
- Table 2 compares NLI vs DSC. However, there is a confound: (axis 1) NLI reduction vs direct fine tuning and (axis 2) RoBERTa-base vs Longformer-base-4096. This makes it difficult to attribute performance differences. If possible, adding separate result rows splitting these would be ideal.
- In Section 5.1, a weighted CE loss is said to be used, however, the weighting scheme is not provided - sqrt, inverse frequency, pre-set?
- Given the small dataset size (~3.45k), 3 epochs is perhaps too conservative. While I understand computation constraints, a short sentence justifying this choice would be helpful. Alternatively, a higher max epoch with early stopping could be an option.
- As per Section 5.2, Longformer max tokens was set to 1024, given the input representation consisting of (multi part full question, answer, subquestion) - this is perhaps conservative given the motivation for Longformers use specified earlier in the paper, a rationale should be provided for this choice.
- Section 5.1 states â€˜All models were trained for 3 epochs' yet Section 5,2 states â€˜Training was conducted for 3â€“5 epochs, with early stopping' - which one is correct?
- In Section 6.1, the author states â€˜class-weighted optimization provides the most robust performance for clarity classification.' - this claim is unsupported as the paper does not include a loss weighting ablation.
- The authors likening of Ambivalent to â€˜Soft Dodge' and Clear Non-Reply to â€˜Hard Dodge' is not correct in light of the task organisers taxonomy (Dodging is only one evasion type of Ambivalent - not Clear Non-Reply).
- While hidden test set scores are provided in Table 2, it would be ideal/transparent to provide rankings in prose, given the shared task context.

Minor notes:

The underlying scientific approaches in this paper are stronger than the current presentation gives them credit for. I include the points below in the hope that they will be useful to the author when representing their work in a potential camera-ready version.

- Assuming the authors are using LaTeX, I'd recommend using \citep more often instead of \citet or \cite. Occasionally in the paper, it can come across unpolished when these are mixed up (e.g., â€˜... computational models that can automatically assess the clarity of responses in political questionâ€“answer interactions Thomas et al. (2024).')
- Large language models (LLMs) acronym defined multiple times - ideally, define once, and reuse LLM/s throughout.
- Related Work and Background sections together, while interesting, are arguably too long. Perhaps they could be merged/shortened to make for more space for system and results?
- Instead of alternating between â€˜The dataset â€¦', â€˜the "I Never Said That" dataset', etc - it would be clearer to state its name and cite, i.e., QEvasion (cite) consistently.
- End of Sections 5.1 and 5.2 appear to repeat each other with inconsistencies.
- Equations (1) and (2) not required in main text of paper. While this is helpful didactic, such knowledge can be assumed of the reader at venues such as SemEval. Perhaps an appendix would be better suited to this?
- Given the low-support classes, it would be nice to see multi-seed runs with variances (even 3 seeds would be valuable). That said, I understand the author's stated computation constraints.
- Some claims need more backing in the literature. For example, â€˜With the advancement of deep learning, supervised models using contextualized embeddings have significantly improved the ability to capture semantic relationships between questions and responses' - supporting references would be helpful here. Another example is â€˜Fine-tuning these pre-trained language models has demonstrated strong performance across sentiment analysis, stance detection, and discourse-level classification.'.
---------------------------------------------------------------------------


Questions for Authors
---------------------------------------------------------------------------
N/A - see detailed comments.
---------------------------------------------------------------------------



============================================================================
                            REVIEWER #2
============================================================================

---------------------------------------------------------------------------
Reviewer's Scores
---------------------------------------------------------------------------
                   Appropriateness (1-5): 4
                           Clarity (1-5): 3
      Originality / Innovativeness (1-5): 2
           Soundness / Correctness (1-5): 2
             Meaningful Comparison (1-5): 2
                      Thoroughness (1-5): 2
                    Recommendation (1-5): 2
               Reviewer Confidence (1-5): 4

Detailed Comments
---------------------------------------------------------------------------
Strengths:
1. Well-motivated NLI reformulation with appropriate architecture choice: The decision to reformulate clarity classification as an NLI problem is the paper's strongest contribution. The intuition that determining whether an answer "clearly addresses" a question maps naturally to entailment/contradiction/neutrality is sound and well-grounded in prior work by Yin et al. (2019). Pairing this with Longformer (up to 4,096 tokens) is a sensible architectural choice given that political interview answers can be lengthy, and the paper provides useful evidence that the DSC model's performance drops by ~12% on answers exceeding 500 tokens while the NLI model maintains stable performance. This finding about long-range dependencies in evasion detection is a genuinely useful observation for the community.
2. Systematic comparison across three diverse modeling paradigms: The paper provides a structured comparison across discriminative fine-tuning (RoBERTa), inference-based reformulation (NLI via Longformer), and generative reasoning (LLM), covering distinct modeling philosophies. The per-class analysis in Table 3 reveals interesting complementary behaviors: the LLM excels at Clear Reply detection (0.78 F1), while the NLI model is strongest on Clear Non-Reply (0.71 F1), and the DSC model leads on Ambivalent (0.73 F1). This complementarity is noteworthy and could motivate future ensemble approaches.
3. Effective handling of class imbalance for minority class detection: The paper demonstrates that applying class-weighted cross-entropy loss in the NLI model substantially improves Clear Non-Reply detection from 0.53 (DSC) to 0.71 F1, an 18-point improvement. Given that Clear Non-Reply constitutes only ~10% of the data, this is a meaningful result that highlights the importance of explicit imbalance mitigation for this task. The insight that "the primary bottleneck in evasion detection stems from majority-class bias rather than insufficient linguistic signal" is well-supported by the data.

Weaknesses:
1. First, the paper's most significant weakness is its failure to situate results within the broader competitive landscape. Thomas et al. (2024), the very paper that introduced the dataset used in this work, reported an instruction-tuned Llama-70B achieving Macro F1 of 0.68 (direct clarity) and 0.682 (evasion-based clarity). The paper's best result (0.67) does not match or exceed these already-published baselines, yet this comparison is never made. Furthermore, other SemEval-2026 Task 6 participants achieved substantially higher scores. The top system (TeleAI) scored 0.89 Macro F1, and the second-ranked system (AsymVerify) scored 0.85. Another participant (KCLarity) achieved 0.74 with zero-shot GPT-5.2. Without contextualizing the 0.67 F1 score against these benchmarks, the paper overstates the effectiveness of its approaches by only comparing its three systems internally. The evasion-based two-step classification strategy explored by Thomas et al. (2024), which the paper ci!
 tes but does not implement, also proved beneficial in their experiments. Its omission should at least be discussed.

2. Several key experimental design choices lack adequate justification or ablation.
Data re-splitting: The authors merged the official training and development partitions and re-partitioned with an 80:20 split, yielding 3,004 training and 752 validation samples. This deviates from the official setup without explanation of why the official splits were inadequate. It also makes results less comparable to other systems that used the standard splits.
NLI hypothesis template: The entire NLI approach depends on a single manually designed hypothesis: "The answer clearly addresses the question: {sub-question}". Schick and Schütze (2021) showed that template phrasing significantly affects performance in cloze-style classification. The lack of any ablation on alternative hypothesis templates is therefore a notable gap. The paper itself acknowledges this in Limitations but does not attempt even a small-scale template comparison.
LLM configuration: The gpt-oss:120b model is used with 5 few-shot examples, but the paper provides no details on example selection strategy, prompt structure beyond mentioning Chain-of-Thought-style reasoning fields, or ablation on the number of examples. The model's performance (0.62 F1) is notably poor compared to zero-shot GPT-5.2 results (0.626 F1 on the same dataset) reported by other teams, which suggests the prompting strategy may be suboptimal. In addition, gpt-oss:120b is a reasoning-optimized mixture-of-experts model with strong agentic capabilities, yet the paper does not leverage any of its distinctive features such as extended reasoning or tool use.
Sequence length: The paper states the maximum sequence length was set "according to hardware limitation (512 tokens for RoBERTa-based models and up to 1024 tokens during experimentation with Longformer)". Longformer supports sequences up to 4,096 tokens, so capping at 1024 due to hardware constraints significantly undermines the stated advantage of choosing Longformer specifically for its extended context capability. This contradiction is not discussed.

3. The results section (Section 6) is thin. Beyond reporting aggregate metrics (Table 2) and per-class F1 (Table 3), the paper provides no confusion matrices, no error analysis of misclassified examples, no statistical significance tests, and no confidence intervals across runs. The "Impact of Context Length" section (6.3) claims a roughly 12% performance drop for DSC on answers exceeding 500 tokens but provides no table, figure, or detailed breakdown to support this claim. For comparison, the KCLarity paper provides extensive ablation studies on input representation, loss weighting, data splitting strategies, masking strategies, and detailed per-label analysis with standard deviations across multiple seeds. The paper also does not examine specific examples where the NLI reformulation succeeds but DSC fails (or vice versa), which would provide deeper insight into the mechanisms underlying the performance differences. The claim about the LLM's "difficulty in distinguishing be!
 tween subtle ambivalence and explicit non-replies" deserves concrete examples and fuller analysis rather than a single sentence.
â€‹
---------------------------------------------------------------------------


Questions for Authors
---------------------------------------------------------------------------
1. Why was Longformer limited to 1024 tokens when its primary advantage is supporting up to 4,096 tokens? What would be the expected performance impact of using the full context window, given that Section 6.3 identifies context length as a key differentiator?
2. Did the authors experiment with alternative NLI hypothesis templates (e.g., "The answer evades the question: {sub-question}" for contradiction, or multi-hypothesis formulations)? Given the acknowledged sensitivity of template-based approaches, even a small ablation would significantly strengthen the claims.
---------------------------------------------------------------------------



============================================================================
                            REVIEWER #3
============================================================================

---------------------------------------------------------------------------
Reviewer's Scores
---------------------------------------------------------------------------
                   Appropriateness (1-5): 5
                           Clarity (1-5): 4
      Originality / Innovativeness (1-5): 3
           Soundness / Correctness (1-5): 2
             Meaningful Comparison (1-5): 2
                      Thoroughness (1-5): 4
                    Recommendation (1-5): 4
               Reviewer Confidence (1-5): 5

Detailed Comments
---------------------------------------------------------------------------
Paper Summary:

This paper describes the Sentiment Syndicate team system for SemEval-2026 Task 6 - Subtask 1. The author compares three strategies: a fine-tuned RoBERTa-based encoder (DSC), a Longformer model trained on hypothesis-augmented input pairs described as NLI, and a prompted large language model. The NLI-reformulated system is reported as the top performer with a macro F1 of 0.67. The title follows the required SemEval format.


Overall Strengths:

1. The strategy comparison covers different modeling paradigms, and the idea of using hypothesis-pair reformulation for this task is a reasonable and promising direction.

2. Very good error analysis and genuine effort to go beyond reporting just aggregate scores.

3. The paper is well-structured and the author clearly motivates the importance of the task.


Weaknesses:

1. The paper frames Strategy 2 around theoretical NLI paradigms (mapping to entailment/neutral/contradiction). However, the implementation simply initializes a Longformer encoder with a random 3-class head and fine-tunes it directly on the task labels. Because the model lacks MNLI-pretraining and does not map to entailment geometry, this is more accurately described as "hypothesis-augmented supervised classification." The terminology should be adjusted to reflect this, or an actual NLI-pretrained checkpoint should be tested. The Yin et al. (2019) citation, which describes zero-shot classification via pre-trained NLI models, is misapplied, it overstates the methodology used and could mislead readers.

2. The DSC and NLI models simultaneously change three independent variables: model architecture, effective context window, and the loss function (unweighted vs. weighted cross-entropy). Because all three variables change at once, it is impossible to attribute the performance gain to the NLI framing. I would strongly recommend controlled ablation studies to isolate these variables.

3. The paper builds a central architectural argument around Longformer's 4096-token capacity. However, the code sets max_length=1024, a discrepancy briefly mentioned in Section 5.2 but ignored in  Section 6.3.

4. The LLM setup is missing reproducibility details, as the exact prompts are not provided. I recommend adding these in the Appendix if space is limited. 


Section-by-Section analysis:

Introduction:

- The breakdown of the three main modeling strategies is concise, well-structured, and easy to follow.

- Providing the GitHub repository link is excellent and very important for reproducibility.

- The paper is missing an explicit statement that the dataset and task are English-only. 

- There is a formatting error in the second paragraph: the task title is displaying inside the Doe et al. (2026) citation parentheses.

- You could add a brief concluding paragraph that states the final F1 score (0.67), the team's leaderboard position, and the headline qualitative finding. 

Related Work:

- Provides a comprehensive literature review that justifies the three distinct modeling strategies used in the system.

- The entire section is a single block of text. It could be broken into 3â€“4 shorter paragraphs, for example: (1) political discourse theory and evasion detection, (2) transformer-based classification methods, (3) NLI as a reformulation framework, (4) LLMs for classification.

- Standard architectural descriptions (e.g., BERT, Longformer, Big Bird) can be shortened to conserve space. 

Background:

- Dataset details such as genre, size, and split distributions are clearly stated. 

- Explicitly addressing the class imbalance is a great setup for your later methodological choices. 

- Adding one brief annotated example of a questionâ€“answer pair with its clarity label would concretely ground the task for readers unfamiliar with the dataset, and would make the class definitions immediately intuitive.

- The paragraph explicitly listing training/dev/test sizes is redundant with Table 1, consider removing it to conserve space.

System Overview:

- Clearly defines and presents the three different modeling configurations the system uses.

- In section 4.1, the input template is presented but it is not stated how the three fields are concatenated into a single string or whether RoBERTa's sequence-pair encoding is used. It should also be stated whether explicit separator tokens are inserted between fields.

Experimental Setup:

- The section provides excellent details for replicating your experiments. However, consider reporting batch size alongside the other hyperparameters. 

- There is a contradiction between "All models were trained for 3 epochs" (Section 5.1) and "3â€“5 epochs, with early stopping" (Section 5.2).

Results: 

- Great Error Analysis.

- You could include confusion matrices in the paper, in the Appendix if space is limited.

- The 12% performance drop figure cited in Section 6.3 for DSC on long sequences is not backed by any table, figure, or supplementary analysis.

- You could experiment with a shorter input template for RoBERTa (e.g., stripping the background {context} and only using the {sub-question} and {answer}) to see how minimizing truncation affects the baseline score.

- I highly recommend adding an ablation study comparing your current base-model approach against a model initialized from an actual NLI-finetuned checkpoint. This will show whether pre-learned entailment geometry actually helps for this specific task, or if the NLI-style input text formatting alone was responsible for your score.
---------------------------------------------------------------------------


Questions for Authors
---------------------------------------------------------------------------
Why was a generic base model chosen for the NLI strategy instead of a checkpoint that was already fine-tuned on NLI datasets? Do you plan to test an NLI-pretrained checkpoint to see if pre-learned entailment geometry improves your results further?

The paper claims that for interview turns exceeding 500 tokens, the DSC model's performance dropped by approximately 12%. Can you provide the exact computation that produced the F1 scores for truncated vs. non-truncated subsets and the sizes of those subsets?
---------------------------------------------------------------------------



============================================================================
                            REVIEWER #4
============================================================================

---------------------------------------------------------------------------
Reviewer's Scores
---------------------------------------------------------------------------
                   Appropriateness (1-5): 5
                           Clarity (1-5): 5
      Originality / Innovativeness (1-5): 3
           Soundness / Correctness (1-5): 3
             Meaningful Comparison (1-5): 3
                      Thoroughness (1-5): 3
                    Recommendation (1-5): 3
               Reviewer Confidence (1-5): 4

Detailed Comments
---------------------------------------------------------------------------
This work delivers a proposal of approaches for the Political Clarity Evasion Detection task.

Strengths
- The paper presents three different approaches to solve the task
- Interesting application of NLI
- Well-written paper

Weaknesses
- Important related work and other approaches not examined (e.g. more advanced LLM methods, multi-agentic approaches)
- No originality or even some elaboration on the used approaches, just applying them to the task
- NLI should be applied in a more thorough way, and not just mapping Entailment to Clear Reply, Neutral to Ambivalent, and Contradiction to Clear NonReply. In NLI entailment is considered to be always relative to the hypothesis wording. This mapping assumes that clarity and responsiveness are aligned.

Suggestions
- The author could split hypotheses to have richer labels when using the NLI approach
---------------------------------------------------------------------------