3η Προγραμματιστική Εργασία, Κ23γ

Ευάγγελος Ταμπαχανιώτης
ΑΜ: 1115202100181

Δημήτριος Μαλλίδης
ΑΜ: 1115202300109

First change that was made was an optimization in sift matching. Instead of calculating euclidean distances completely within for loops, we used eigen matrices to calculate and store the heavy calculations which are the squared norms and the dot products. That way for loop builds the distances using numbers already calculated. We lost early stoppage but runtime was halved. Results remained the same.