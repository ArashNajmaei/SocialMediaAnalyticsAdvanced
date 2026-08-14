# STM guidance

The app's Regression Studio is post-topic-model regression and is not the same as Structural Topic Modeling (STM).

Use the in-app STM export buttons to download:
1. `stm_input.csv` containing raw text and original metadata.
2. `run_stm.R`, a starter R script using the `stm` package.

STM is most appropriate when document metadata is intended to explain topic prevalence and/or topic content inside the topic model itself. BERTopic can remain the semantic discovery model, while STM can be used as a complementary inferential model.
