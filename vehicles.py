import numpy as np
import pandas as pd

from sklearn.cluster import AgglomerativeClustering, KMeans
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
%matplotlib inline 



sv_data = pd.read_csv("vehicles_silhouette.csv", index_col="vehicule_id")

sv_data.head()
sv_data.info()
sv_data.describe()

plt.figure(figsize=(20,7))

sv_data.boxplot()
plt.xticks(rotation=45)
plt.show()



mms = MinMaxScaler()
scaledData = mms.fit_transform(sv_data)
sv_data = pd.DataFrame(scaledData, index=sv_data.index, columns=sv_data.columns)


km = KMeans(n_clusters=45)
km.fit(sv_data)

centroid_kmeans1 = km.cluster_centers_

kmeans1_predictions = km.labels_
pd.DataFrame(kmeans1_predictions).value_counts()

Z= linkage(centroid_kmeans1, method="ward", metric="euclidean")
plt.figure(figsize=(12,5))
dendrogram(Z )
plt.show()

n_clusters_cah=3
cah = AgglomerativeClustering(n_clusters=3)
cah.fit(centroid_kmeans1)
cah_clusters = cah.labels_
sv_data['cluster_CAH'] =  kmeans1_predictions

centroids_cah = sv_data.groupby("cluster_CAH")[''].mean()
sv_data=sv_data.drop("cluster_CAH", axis=1)


# seconde analyse
km = KMeans(init=centroids_cah, n_clusters=n_clusters_cah)
km.fit(sv_data)

kmeans2_predictions = km.labels_

classes = pd.read_csv("classes_vehicles.csv", index_col=0, sep=";")
classes.head()