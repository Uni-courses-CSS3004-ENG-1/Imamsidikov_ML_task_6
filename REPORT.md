# Task 6 report

Student ID: S24072954
Variant: 2 (24072954 % 4 = 2)

## Part A — Who will leave?

1. Columns used, and every column left out with its reason: I used city, plan, contract (one-hot), age, tenure_months, monthly_fee_tg, data_used_gb, support_calls_90d, late_payments_12m and outages_90d. customer_id is only an ID, so I did not use it. I also removed days_since_last_login. At first the model with it gave 0.95, which looked too high. Then I saw that it is counted to the export date, and train was exported after the churners left (they have around 56 days, others 3.5). Test was exported on the snapshot day, so this will not work there.
2. My estimate of precision at 10 %, and how I got it: around 0.54 (± 0.03). I did 5-fold stratified CV 3 times with different seeds and in every fold I looked at the top 10 % of the held-out part. The model never saw these rows and the 15 results were close to each other, so I think the number is ok. Final model is gradient boosting.
3. One limit of my model: it was trained on June customers and is used for September, so if people leave for other reasons in autumn it can work worse.

## Part B — Customer types, and records to check

1. What I did to the columns before clustering, and why: customer_id and account_number are IDs, I dropped them. Other columns had long tails (for roaming most people have 0 or 1 day, but some have 15), so I used log1p. After that StandardScaler, because tenge and minutes are much bigger numbers than GB.
2. How I chose the number of groups, and one line per group: I tried KMeans with k from 2 to 8, and k = 4 had the highest silhouette (0.48, next was 0.44). Gaussian mixture with 4 gave nearly the same groups (ARI 0.93–0.99).
   - 0, travellers (395): around 9 roaming days and many top-ups, spend around 8,600 tg
   - 1, voice callers (614): a lot of calls (about 890 min) but only 8 GB, around 8,200 tg
   - 2, data users (706): around 41 GB, not many calls, around 8,700 tg
   - 3, light users (285): 4 GB and 125 min, they pay the least (around 2,950 tg)
3. How I decided which records are suspicious: the bill should depend on usage, so I predicted it from usage and group with linear regression (out-of-fold) and compared with the real bill. 40 customers were 2,500–4,700 tg off, and after them the next one is only 885 tg, so I listed these 40.

## Part C — Support messages

1. My estimate of macro-F1, and how I got it: around 0.83 with 5-fold stratified CV (3 seeds), TF-IDF on words and logistic regression. Before that I cut the "Ref KZ-.., desk .." line. With this line CV was 0.99, but in the test file the desk code agrees with my predictions only in 22 % of tickets, so it is not useful for new tickets.
2. The words my model relies on most for each topic, and what that told me: billing: payment, charged, refund, fee. Network: down, dropping, signal, coverage. Device: router, sim, modem, esim. Account: number, registered, mistake, profile. When I still had the ref line, the top word in every topic was the desk code (m2, t9, k4, r7). So the model learned the system code and not the problem. After removing it the words make sense.
