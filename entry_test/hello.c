#include <stdio.h>
#include <stdlib.h>
long fn_0(void);
long fn_0(void) {
    long v[128];
  long sp = 0, ret = 0;
  v[sp] = 42;
  sp += 1;
  printf("%ld\n", v[sp-1]);
  v[sp] = 0;
  sp += 1;
  sp -= 1;
  return v[sp-1];
  return 0;
  return 0;
}
int main(void) {
  fn_0();
  return 0;
}
