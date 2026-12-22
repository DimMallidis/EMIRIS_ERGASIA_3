3η Προγραμματιστική Εργασία, Κ23γ

Ευάγγελος Ταμπαχανιώτης
ΑΜ: 1115202100181

Δημήτριος Μαλλίδης
ΑΜ: 1115202300109

First change that was made was an optimization in sift matching. Instead of calculating euclidean distances completely within for loops, we used eigen matrices to calculate and store the heavy calculations which are the squared norms and the dot products. That way for loop builds the distances using numbers already calculated. We lost early stoppage but runtime was halved. Results remained the same.

Dimitris will run the experiments.

We keep the S keypoints with the highest SIFT response per image (cv::SIFT::create(S), cut at exactly S), instead of a random subset, so that both images of a pair tend to keep the same strong points and fewer true correspondences are lost. With ties in response OpenCV can return more than S points, so we cut the list to S and keep the matching descriptors.

IVF centroids from a √n database sample.

Image ids: an HPatches image is `<sequence>/<j>` (for example `v_bird/1` for the query, `v_bird/4` for a relevant image) and a MIRFlickr image is its file name, `im<N>.jpg`.

Distractors: for a given D, the database uses the first D MIRFlickr images that have SIFT points, in numeric file order (`im1.jpg`, `im2.jpg`, ...). Images without SIFT points are skipped, so the smaller D sets are part of the larger ones.
