# LI-Medium: plan of the final test. DRAFT, needs the owner's approval

## Test days: the rule (written before any count of LI-Medium was seen)
Only transactions and laundering transactions per day are used. Mon-Fri and Sat-Sun are compared separately.
1. A day is *normal* if it has at least 25% of the transactions of the largest day of its type, and its laundering share is at
   most 5 times the share of the whole file.
2. Test days = all days where the day and the day before (validation) are normal and at least 7 normal days lie before the
   validation day, so that training has seen every weekday once.
3. If this gives fewer than 6 test days, rule 2 uses 5 training days, as on LI-Small and HI-Small.
