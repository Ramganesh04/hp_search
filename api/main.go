package main

import (
	"context"
	"log"
	"net/http"
	"time"

	"github.com/gin-gonic/gin"
	"go.mongodb.org/mongo-driver/bson"
	"go.mongodb.org/mongo-driver/bson/primitive"
	"go.mongodb.org/mongo-driver/mongo"
	"k8s.io/client-go/kubernetes"
)

func createJob(jobsCollection *mongo.Collection, k8sClient *kubernetes.Clientset, namespace string) gin.HandlerFunc {
	return func(c *gin.Context) {
		var varHyper Hyperparameters
		if err := c.ShouldBindJSON(&varHyper); err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
		job := job{
			TimeCreated:     time.Now(),
			TotalParameters: varHyper.Gates * varHyper.NetworkLayers,
			Hyperparameters: varHyper,
			Status:          "Pending",
		}
		ctx, cancel := context.WithTimeout(c.Request.Context(), 3*time.Second)
		defer cancel()

		result, err := jobsCollection.InsertOne(ctx, job)
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}

		// Spawn worker and check for overflow in background
		go func() {
			if err := ensureWorkerJob(k8sClient, namespace); err != nil {
				log.Printf("WARN: ensureWorkerJob: %v", err)
			}
			// Overflow check: if job is still Pending after 10s, spawn another worker
			time.Sleep(10 * time.Second)
			ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
			defer cancel()
			pending, err := jobsCollection.CountDocuments(ctx, bson.M{"status": "Pending"})
			if err == nil && pending > 0 {
				log.Printf("INFO: %d Pending after 10s — spawning overflow worker", pending)
				if err := spawnWorkerJob(k8sClient, namespace); err != nil {
					log.Printf("WARN: spawnWorkerJob: %v", err)
				}
			}
		}()

		c.JSON(http.StatusOK, gin.H{"id": result.InsertedID})
	}
}

func updateJob(jobsCollection *mongo.Collection) gin.HandlerFunc {
	return func(c *gin.Context) {
		oid, err := primitive.ObjectIDFromHex(c.Param("id"))
		if err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": "invalid id"})
			return
		}
		var varHyper Hyperparameters
		if err := c.ShouldBindJSON(&varHyper); err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
		filter := bson.M{"_id": oid, "status": "Pending"}
		update := bson.M{"$set": bson.M{"hyperparameters": varHyper}}

		ctx, cancel := context.WithTimeout(c.Request.Context(), 3*time.Second)
		defer cancel()

		result, err := jobsCollection.UpdateOne(ctx, filter, update)
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}
		c.JSON(http.StatusOK, result)
	}
}

func listJobs(jobsCollection *mongo.Collection) gin.HandlerFunc {
	return func(c *gin.Context) {
		ctx, cancel := context.WithTimeout(c.Request.Context(), 5*time.Second)
		defer cancel()

		// Optional query param ?status=Pending
		filter := bson.M{}
		if status := c.Query("status"); status != "" {
			filter["status"] = status
		}

		cursor, err := jobsCollection.Find(ctx, filter)
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}
		defer cursor.Close(ctx)

		var jobs []job
		if err := cursor.All(ctx, &jobs); err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}

		c.JSON(http.StatusOK, jobs)
	}
}

func getJobByID(jobsCollection *mongo.Collection) gin.HandlerFunc {
	return func(c *gin.Context) {
		oid, err := primitive.ObjectIDFromHex(c.Param("id"))
		if err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": "invalid id"})
			return
		}

		ctx, cancel := context.WithTimeout(c.Request.Context(), 3*time.Second)
		defer cancel()

		var j job
		if err := jobsCollection.FindOne(ctx, bson.M{"_id": oid}).Decode(&j); err != nil {
			if err == mongo.ErrNoDocuments {
				c.JSON(http.StatusNotFound, gin.H{"error": "job not found"})
				return
			}
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}

		c.JSON(http.StatusOK, j)
	}
}
func main() {
	client := connectToMongo()
	db := client.Database(getenv("MONGO_DB", "jobsdb"))
	jobsCollection := db.Collection(getenv("MONGO_COLLECTION", "jobs"))
	defer func() {
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		client.Disconnect(ctx)
	}()

	// Initialize K8s client
	k8sClient := newK8sClient()
	namespace := getenv("WORKER_NAMESPACE", "default")

	r := gin.Default()
	r.POST("/jobs", createJob(jobsCollection, k8sClient, namespace))
	r.GET("/jobs", listJobs(jobsCollection))
	r.GET("/jobs/:id", getJobByID(jobsCollection))
	r.PATCH("/jobs/:id", updateJob(jobsCollection))
	r.Run(":8000")
}
