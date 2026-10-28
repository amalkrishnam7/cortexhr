def attendance_reason(row: dict) -> tuple[str, str]:
    if row.get("unpaid_absence_days", 0) >= 5:
        return (
            "HIGH_UNPAID_ABSENCE",
            "Unpaid absence is unusually high; verify attendance and leave records.",
        )

    if row.get("late_arrivals", 0) >= 10:
        return (
            "HIGH_LATE_ARRIVALS",
            "Late arrivals are unusually frequent; verify attendance records.",
        )

    return (
        "ATTENDANCE_MODEL_OUTLIER",
        "The attendance detector marked this record as unusual; review the attendance features.",
    )


def payroll_reason(row: dict) -> tuple[str, str]:
    if row.get("duplicate_rule", 0) == 1:
        return (
            "DUPLICATE_PAYMENT",
            "A possible duplicate payment was detected; verify the payroll records.",
        )

    if row.get("invalid_net_pay_rule", 0) == 1:
        return (
            "ZERO_OR_NEGATIVE_NET",
            "Net pay is zero or negative; verify pay components and deductions.",
        )

    if row.get("overtime_ratio", 0) > 0.20:
        return (
            "HIGH_OVERTIME_RATIO",
            "Overtime is high relative to gross pay; verify approved overtime.",
        )

    if row.get("ded_ratio", 0) > 0.40:
        return (
            "HIGH_DEDUCTION_RATIO",
            "Deductions are high relative to gross pay; verify the deduction breakdown.",
        )

    if row.get("gross_vs_fixed", 0) > 1.50:
        return (
            "GROSS_FIXED_MISMATCH",
            "Gross pay is substantially above fixed monthly gross; verify overtime and variable pay.",
        )

    if row.get("net_ratio", 1) < 0.50:
        return (
            "LOW_NET_PAY_RATIO",
            "Net pay is low relative to gross pay; review deductions and payroll inputs.",
        )

    return (
        "PAYROLL_MODEL_OUTLIER",
        "The payroll detector marked this record as unusual; review its pay components.",
    )