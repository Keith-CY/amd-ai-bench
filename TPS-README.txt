HIP EP generation rate | 3-TPS.cmd

Open 3-TPS.cmd in the existing Windows benchmark folder. It reads the most
recent HIP EP record and can use the cached interpreter, model and runtime.

Press Enter to exit after reading the record.
Enter 1 for three measured requests with 2,048 input and 256 output tokens.
Enter 2 to add three requests with 16,384 input and 128 output tokens.
The follow-up runs offline. Use 5-HIP.cmd first if the cache is incomplete.

The runner uses fixed synthetic token IDs and excludes each group warm-up.
TTFT covers input submission through the first visible generated token.
Decode covers the remaining generated tokens divided by their elapsed time.
The batch metric counts all sequences. input_to_first_tps includes the first
generated token and must be interpreted separately from prompt-only prefill.
Each group reports the median across valid repetitions.

The full HIP EP suite also compares performance before and after 90 consecutive
requests and measures batches of 1, 2 and 4. Check the reported execution device,
generated token counts and run status before interpreting the results.
