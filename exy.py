with open("data.txt", "w") as f:
    for i in range(1, 10000):
        f.write(f"{i} {i**2}\n")

print("data2.txt created.")
