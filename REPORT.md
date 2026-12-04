# Task 6 report

Student ID: S24072954
Variant: 2 (24072954 % 4 = 2)

## Part A — Who will leave?

1. Columns used, and every column left out with its reason: city, plan, contract (one-hot), age, tenure_months, monthly_fee_tg, data_used_gb, support_calls_90d, late_payments_12m, outages_90d. Left out: customer_id (only an ID) and days_since_last_login, because it is counted to the export date. Train was exported after churners left (about 56 days vs 3.5 for others), test on the snapshot day, so it is leakage (CV 0.95 with it).
2. My estimate of precision at 10 %, and how I got it: about 0.54 (± 0.03), from 5-fold stratified CV with 3 seeds, measured on the top 10 % of each held-out fold. I trust it because the rows are unseen, the leaky column is not used and all 15 folds are close. Model: gradient boosting.
3. One limit of my model: it learns from June customers but scores September customers, so seasonal changes can lower the real precision.

## Part B — Customer types, and records to check

1. What I did to the columns before clustering, and why: I removed the IDs (customer_id, account_number). The usage columns are skewed, so I used log1p, then StandardScaler so tenge and minutes do not dominate KMeans.
2. How I chose the number of groups, and one line per group: KMeans for k = 2–8. k = 4 had the best silhouette (0.48, next 0.44) and a Gaussian mixture agreed (ARI 0.93–0.99).
   - 0, travellers (395): about 9 roaming days, the most top-ups, spend about 8,600 tg
   - 1, voice callers (614): about 890 minutes but only 8 GB, spend about 8,200 tg
   - 2, data users (706): about 41 GB and few calls, spend about 8,700 tg
   - 3, light users (285): about 4 GB and 125 minutes, the lowest spend (about 2,950 tg)
3. How I decided which records are suspicious: I predicted the bill from usage and group (out-of-fold linear regression). 40 customers are 2,500–4,700 tg off, the 41st only 885 tg, so I took these 40.

## Part C — Support messages

1. My estimate of macro-F1, and how I got it: about 0.83, from 5-fold stratified CV with 3 seeds (TF-IDF words + logistic regression). I removed the "Ref KZ-.., desk .." line first: with it CV was 0.99, but on the test file the desk code matches my predictions only in 22 % of tickets.
2. The words my model relies on most for each topic, and what that told me: billing: payment, charged, refund, fee. Network: down, dropping, signal, coverage. Device: router, sim, modem, esim. Account: number, registered, mistake, profile. Before cleaning, the top word for every topic was the desk code (m2, t9, k4, r7), so the model was reading the system code, not the message. Now it uses real problem words.
