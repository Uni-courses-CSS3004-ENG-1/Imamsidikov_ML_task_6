# Task 6 report

Student ID: S24072954
Variant: 2 (24072954 % 4 = 2)

## Part A — Who will leave?

1. Columns used, and every column left out with its reason: I used city, plan and contract (one-hot encoded), and also age, tenure_months, monthly_fee_tg, data_used_gb, support_calls_90d, late_payments_12m and outages_90d. I did not use customer_id because it is only an ID. I also did not use days_since_last_login. This column is counted until the export date, and the train file was exported on 15 September, when the churners had already left. Because of this, churners have about 56 days and other customers about 3.5. The test file was exported on the snapshot date, so this difference does not exist there. With this column my CV result was 0.95, which is not realistic. It is data leakage.
2. My estimate of precision at 10 %, and how I got it: about 0.54 (± 0.03). I used 5-fold stratified cross-validation on the train data and repeated it with 3 different random seeds. In each fold I took the 10 % of test-fold customers with the highest scores and checked how many of them really churned. This is the same metric that is used for grading. I think the estimate is reliable because the model is always tested on rows it did not see, I do not use the leaky column, and the results of all 15 folds are close. My final model is gradient boosting (depth 2, 150 trees). Logistic regression gave 0.51, so boosting was a bit better. The most important columns were contract, tenure and support calls.
3. One limit of my model: the model learns from customers in June, but it predicts for customers in September. If the reasons for leaving are different in autumn (for example a new tariff or an offer from another operator), the real precision can be lower. Also, app activity could be a useful sign of churn, but I could not use it because of the leakage.

## Part B — Customer types, and records to check

1. What I did to the columns before clustering, and why: I removed customer_id and account_number because they are IDs. The account number is a large 6-digit number, and it would change the distances without any meaning. The usage columns are skewed. For example, most people have 0 or 1 roaming days, but some have 15. So I used log1p first. Then I used StandardScaler, because tenge and minutes have much bigger values than GB and top-ups, and without scaling they would control the KMeans result.
2. How I chose the number of groups, and one line per group: I ran KMeans with k from 2 to 8 and compared the silhouette scores. k = 4 had the best score (0.48, the next one was k = 5 with 0.44). I also checked with a Gaussian mixture with 4 groups, and the groups were almost the same (ARI 0.93–0.99). So I chose 4 groups:
   - 0, travellers (395): about 9 roaming days, 20 GB, the most top-ups (about 6), spend about 8,600 tg
   - 1, voice callers (614): about 890 minutes but only 8 GB, spend about 8,200 tg
   - 2, data users (706): about 41 GB and not many calls (about 150 min), spend about 8,700 tg
   - 3, light users (285): about 4 GB, 125 minutes, 2 top-ups, the lowest spend (about 2,950 tg)
3. How I decided which records are suspicious: I thought that the bill should match the usage of the customer. I predicted monthly_spend_tg from the usage columns and the group with linear regression. I used out-of-fold predictions, so no customer predicts their own bill. Then I compared the real bill with the predicted bill. For most customers the difference is less than 900 tg, but for 40 records it is 2,500–4,700 tg. For example, one customer used 3 GB and paid 7,227 tg, but the model expected about 2,500 tg. The 41st customer has a difference of only 885 tg, so there is a clear break after 40. I also tried IsolationForest, but it found only 4 of these 40, because it looks for unusual customers and not for wrong bills. At the end I checked the groups of these 40 customers again with the predicted bill, and 3 of them changed group.

## Part C — Support messages

1. My estimate of macro-F1, and how I got it: about 0.83. First I removed the "Ref KZ-.., desk .." line at the end of each ticket. Then I used TF-IDF with single words and logistic regression (C = 20). I tested it with 5-fold stratified cross-validation, repeated 3 times, on the 1,600 train tickets. A linear SVM gave almost the same result. Device was the most difficult topic (F1 0.81) and billing was the easiest (0.84). When I kept the ref line, the CV result was 0.99, and this looked strange. In the test file the desk code matches my predictions only in 22 % of tickets, which is almost random. So the 0.99 result would not work for new tickets.
2. The words my model relies on most for each topic, and what that told me:
   - billing: payment, charged, refund, fee, price, card, month
   - network: keeps, network, down, dropping, signal, coverage, building
   - device: router, sim, modem, phone, esim, hotspot, tablet
   - account: number, registered, mistake, profile, address, family, members

   Before I removed the ref line, the most important word for every topic was the desk code (m2, t9, k4, r7). This means the model was reading the system code, not the customer's message. After cleaning, the top words are normal words for each topic, so I think the model will also work on new tickets. Most of the remaining errors are tickets where the customer writes about two different problems, or where most of the text is general phrases like "I called last week".
