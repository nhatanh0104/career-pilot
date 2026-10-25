# Product Review Classifier (Personal Project)

## Goal

I wanted hands-on experience with deep learning on a real text problem instead of only following course notebooks. Product reviews from a public grocery dataset were a good fit: the support team at work cares about complaint types, and I could compare a transformer with the classical baseline I already knew how to build.

## Approach

I hand-labeled 3,000 reviews into six complaint types such as freshness, missing items, late delivery and packaging, with an "other" class for the rest. I kept a separate test set of 600 reviews that I labeled last and did not look at while tuning. The baseline was TF-IDF features with logistic regression, which reached 0.78 macro-F1.

I then fine-tuned DistilBERT with the Hugging Face Transformers Trainer on a free cloud GPU notebook. With three epochs, a small learning rate and class weights for the rare classes, it reached 0.87 macro-F1 on the test set. Most remaining errors were reviews that mentioned two problems at once, which suggests the task should really be multi-label.

## Serving

To learn the deployment side, I wrapped the model in a FastAPI endpoint, packaged it in a Docker image, and ran it on my laptop and on a small cloud VM. Inference on CPU took about 40 ms per review. I logged every prediction with its confidence to a SQLite file so I could review low-confidence cases and add them to the training data. I have not yet set up automated retraining, monitoring dashboards or GPU serving; those are areas I would like to grow into.
