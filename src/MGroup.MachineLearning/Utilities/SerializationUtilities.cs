namespace MGroup.MachineLearning.Utilities
{
	using System;
	using System.Collections.Generic;
	using System.Text;
	using System.Text.Json;

	public static class SerializationUtilities
	{
		public static double[,] DeserializeArray2D(string path)
		{
			using var stream = File.OpenRead(path);
			using var document = JsonDocument.Parse(stream);

			var root = document.RootElement;

			int[] dimensions = root.GetProperty("Dimensions")
				.EnumerateArray().Select(x => x.GetInt32()).ToArray();

			double[] values = root.GetProperty("Values")
				.EnumerateArray().Select(x => x.GetDouble()).ToArray();

			var result = new double[dimensions[0], dimensions[1]];

			Buffer.BlockCopy(values, 0, result, 0, values.Length * sizeof(double));

			return result;
		}

		public static double[,,] DeserializeArray3D(string path)
		{
			using var stream = File.OpenRead(path);
			using var document = JsonDocument.Parse(stream);

			var root = document.RootElement;

			int[] dimensions = root.GetProperty("Dimensions")
				.EnumerateArray().Select(x => x.GetInt32()).ToArray();

			double[] values = root.GetProperty("Values")
				.EnumerateArray().Select(x => x.GetDouble()).ToArray();

			var result = new double[dimensions[0], dimensions[1], dimensions[2]];

			Buffer.BlockCopy(values, 0, result, 0, values.Length * sizeof(double));

			return result;
		}

		public static double[,,,] DeserializeArray4D(string path)
		{
			using var stream = File.OpenRead(path);

			using var document = JsonDocument.Parse(stream);
			var root = document.RootElement;

			int[] dimensions = root.GetProperty("Dimensions")
				.EnumerateArray().Select(x => x.GetInt32()).ToArray();

			double[] values = root.GetProperty("Values")
				.EnumerateArray().Select(x => x.GetDouble()).ToArray();

			var result = new double[
				dimensions[0], dimensions[1], dimensions[2], dimensions[3]];

			Buffer.BlockCopy(values, 0, result, 0, values.Length * sizeof(double));

			return result;
		}

		public static void SerializeArray2D(string path, double[,] data)
		{
			var serialized = new
			{
				Dimensions = new[]
				{
					data.GetLength(0),
					data.GetLength(1)
				},
				Values = data.Cast<double>().ToArray()
			};

			using var stream = File.Create(path);
			JsonSerializer.Serialize(stream, serialized);
		}

		public static void SerializeArray3D(string path, double[,,] data)
		{
			var serialized = new
			{
				Dimensions = new[]
				{
					data.GetLength(0),
					data.GetLength(1),
					data.GetLength(2)
				},
				Values = data.Cast<double>().ToArray()
			};

			using var stream = File.Create(path);
			JsonSerializer.Serialize(stream, serialized);
		}

		public static void SerializeArray4D(string path, double[,,,] data)
		{
			var serialized = new
			{
				Dimensions = new[]
				{
					data.GetLength(0),
					data.GetLength(1),
					data.GetLength(2),
					data.GetLength(3)
				},
				Values = data.Cast<double>().ToArray()
			};

			using var stream = File.Create(path);
			JsonSerializer.Serialize(stream, serialized);
		}

		public static T[] LoadObjects<T>(string path)
		{
			using var stream = File.OpenRead(path);

			using JsonDocument document = JsonDocument.Parse(stream);

			return document.RootElement.EnumerateArray().Select(item =>
			{
				string typeName = item.GetProperty("Type").GetString()!;
				Type type = Type.GetType(typeName, throwOnError: true)!;

				object result = JsonSerializer.Deserialize(item.GetProperty("Data").GetRawText(), type)!;

				return (T)result;
			}).ToArray();
		}
	}
}
