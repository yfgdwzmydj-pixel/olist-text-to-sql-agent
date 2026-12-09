from olist_agent.charts import ChartSpec, choose_chart


def test_bar_chart_for_label_and_number() -> None:
    spec = choose_chart(["category", "revenue"], [["toys", 10.0], ["books", 5.0]])
    assert spec == ChartSpec(kind="bar", x="category", y="revenue")


def test_line_chart_for_time_axis_even_when_numeric() -> None:
    spec = choose_chart(["month", "orders"], [[1, 800], [2, 1700], [3, 2600]])
    assert spec == ChartSpec(kind="line", x="month", y="orders")


def test_no_chart_for_single_value_or_single_row() -> None:
    assert choose_chart(["count"], [[5], [6]]) is None
    assert choose_chart(["state", "orders"], [["SP", 10]]) is None


def test_no_chart_when_labels_repeat() -> None:
    rows = [[2017, "toys", 1.0], [2017, "books", 2.0], [2018, "toys", 3.0]]
    assert choose_chart(["year", "category", "revenue"], rows) is None


def test_no_chart_without_numbers_or_with_ids_only() -> None:
    assert choose_chart(["state", "city"], [["SP", "a"], ["RJ", "b"]]) is None
    assert choose_chart(["score", "count"], [[1, 10], [2, 20]]) is None  # ambiguous axis
