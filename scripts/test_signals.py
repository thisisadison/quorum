from quorum.signals import entropy

print()
print(entropy([0.98, 0.01, 0.01]))   # ~0.112
print(entropy([0.05, 0.90, 0.05]))   # ~0.394
print(entropy([1/3, 1/3, 1/3]))      # ~1.099
print()