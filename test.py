from engine import Value

a = Value(2.0)
b = Value(3.0)
c = a * b + a**2  # forward: 2*3 + 2**2 = 10
c.backward()

print(a.grad)  # expect 7.0  (dc/da = b + 2a = 3 + 4)
print(b.grad)  # expect 2.0  (dc/db = a = 2)
print(c)       # expect Value(data=10.0, grad=1)