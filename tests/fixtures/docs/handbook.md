---
owner: HR
acl: [hr, all-staff]
effective: 2025-01-01
---

# HR Handbook

Welcome to the handbook. It explains leave, remote work and expenses.

## Leave Policy

All leave requests go through the HR portal.

### Sick Leave

Sick leave over 2 days needs a medical certificate within 3 days of returning, unless the employee is hospitalised, in which case the hospital discharge summary is enough.

To apply for sick leave:

1. Tell your manager before 10:00 on the first day.
2. Upload the medical certificate in the HR portal.
3. Confirm your return date by email.

| Leave type | Days per year | Certificate needed |
| ---------- | ------------- | ------------------ |
| Sick leave | 12            | After 2 days       |
| Earned     | 15            | No                 |
| Unpaid     | 30            | Manager approval   |

Run the helper to check your balance:

```bash
# show the remaining days
hrctl leave balance --type sick

# apply for three days
hrctl leave apply --type sick --days 3
```

### Bereavement Leave

Employees get 5 paid days after the death of a close relative. Contact HR to extend the leave in special cases.

### Holidays

See the yearly list.

## Remote Work

Remote work needs written approval from the team lead. Equipment is returned within 14 days after the contract ends.
