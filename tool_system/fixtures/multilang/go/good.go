// Fixture: a package, a struct and a method.
package main

import "fmt"

type Acc struct {
	total int
}

func (a *Acc) Add(v int) int {
	a.total += v
	return a.total
}

func main() {
	a := &Acc{}
	fmt.Println(a.Add(42))
}
