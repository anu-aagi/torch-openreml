# Formula parser test plan

Check term precedence, de-duplication, subtraction, intercept scope and quoted
names directly on the parsed specification. Check block order when expanding
nested grouping factors and numeric double bars. Reject unsupported expressions,
empty clauses, extra tokens and malformed parentheses without executing code.
