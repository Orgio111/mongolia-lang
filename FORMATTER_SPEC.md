Collapse runs of two or more ASCII spaces between adjacent lexer tokens to one
when the gap contains only spaces. Preserve comments, literals, indentation after
line breaks and original keyword spelling. Malformed lexemes produce no edit.
